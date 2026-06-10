import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE = 224
GRID = 7
PRED_PER_CELL = 1
CHANNELS = 1 + PRED_PER_CELL * 5


class LightTextDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, CHANNELS, 1),
        )

    def forward(self, x):
        return self.net(x)


def labelme_shapes_to_boxes(shapes, width, height):
    boxes = []
    for shape in shapes:
        points = shape.get("points") or []
        if len(points) < 2:
            continue
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        x1 = max(0.0, min(x1, width - 1.0))
        y1 = max(0.0, min(y1, height - 1.0))
        x2 = max(0.0, min(x2, width - 1.0))
        y2 = max(0.0, min(y2, height - 1.0))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append([x1, y1, x2, y2])
    return boxes


def prepare_data(zip_path, out_dir, seed=42, val_ratio=0.15):
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    ann_dir = out_dir / "annotations"
    split_dir = out_dir / "splits"
    image_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        json_names = sorted(n for n in names if n.startswith("object_detection/data/") and n.endswith(".json"))
        image_names = {Path(n).name: n for n in names if n.startswith("object_detection/data/") and Path(n).suffix.lower() in IMAGE_EXTS}
        items = []
        for json_name in tqdm(json_names, desc="prepare annotations"):
            raw = json.loads(zf.read(json_name).decode("utf-8"))
            image_name = raw.get("imagePath") or (Path(json_name).stem + ".jpg")
            if image_name not in image_names:
                matches = [name for name in image_names if Path(name).stem == Path(image_name).stem]
                if not matches:
                    continue
                image_name = matches[0]
            image_out = image_dir / image_name
            if not image_out.exists():
                with zf.open(image_names[image_name]) as src, image_out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            with Image.open(image_out) as im:
                width, height = im.size
            boxes = labelme_shapes_to_boxes(raw.get("shapes", []), width, height)
            if not boxes:
                continue
            ann = {"image": image_name, "width": width, "height": height, "boxes": boxes}
            (ann_dir / f"{Path(image_name).stem}.json").write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")
            items.append(image_name)

    random.Random(seed).shuffle(items)
    val_count = max(1, int(len(items) * val_ratio))
    (split_dir / "train.txt").write_text("\n".join(items[val_count:]), encoding="utf-8")
    (split_dir / "val.txt").write_text("\n".join(items[:val_count]), encoding="utf-8")
    print(f"prepared {len(items[val_count:])} train and {len(items[:val_count])} val images in {out_dir}")


def encode_target(boxes, width, height):
    target = torch.zeros(CHANNELS, GRID, GRID, dtype=torch.float32)
    for x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        col = min(GRID - 1, max(0, int(cx * GRID)))
        row = min(GRID - 1, max(0, int(cy * GRID)))
        if target[0, row, col] == 1:
            continue
        target[0, row, col] = 1.0
        target[1, row, col] = cx * GRID - col
        target[2, row, col] = cy * GRID - row
        target[3, row, col] = bw
        target[4, row, col] = bh
        target[5, row, col] = 1.0
    return target


class TextGridDataset(Dataset):
    def __init__(self, data_dir, split="train"):
        self.data_dir = Path(data_dir)
        split_file = self.data_dir / "splits" / f"{split}.txt"
        self.items = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        image_name = self.items[idx]
        ann_path = self.data_dir / "annotations" / f"{Path(image_name).stem}.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        image = Image.open(self.data_dir / "images" / image_name).convert("RGB")
        image = image.resize((IMG_SIZE, IMG_SIZE))
        return F.to_tensor(image), encode_target(ann["boxes"], ann["width"], ann["height"]), image_name


def detection_loss(pred, target):
    obj_target = target[:, 0]
    obj_loss = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], obj_target, pos_weight=torch.tensor(8.0, device=pred.device))
    pos = obj_target > 0.5
    if pos.any():
        xy_loss = nn.functional.mse_loss(torch.sigmoid(pred[:, 1:3].permute(0, 2, 3, 1)[pos]), target[:, 1:3].permute(0, 2, 3, 1)[pos])
        wh_loss = nn.functional.mse_loss(torch.sigmoid(pred[:, 3:5].permute(0, 2, 3, 1)[pos]), target[:, 3:5].permute(0, 2, 3, 1)[pos])
        conf_loss = nn.functional.binary_cross_entropy_with_logits(pred[:, 5][pos], target[:, 5][pos])
    else:
        xy_loss = wh_loss = conf_loss = torch.tensor(0.0, device=pred.device)
    return obj_loss + 5.0 * xy_loss + 5.0 * wh_loss + conf_loss


def decode_output(pred, score_thresh=0.2):
    pred = pred.detach().cpu()
    obj = torch.sigmoid(pred[0])
    boxes = []
    for row in range(GRID):
        for col in range(GRID):
            conf = torch.sigmoid(pred[5, row, col]).item()
            score = obj[row, col].item() * conf
            if score < score_thresh:
                continue
            px = torch.sigmoid(pred[1, row, col]).item()
            py = torch.sigmoid(pred[2, row, col]).item()
            pw = torch.sigmoid(pred[3, row, col]).item()
            ph = torch.sigmoid(pred[4, row, col]).item()
            cx = (col + px) / GRID
            cy = (row + py) / GRID
            x1 = max(0.0, (cx - pw / 2.0) * IMG_SIZE)
            y1 = max(0.0, (cy - ph / 2.0) * IMG_SIZE)
            x2 = min(IMG_SIZE - 1.0, (cx + pw / 2.0) * IMG_SIZE)
            y2 = min(IMG_SIZE - 1.0, (cy + ph / 2.0) * IMG_SIZE)
            if x2 - x1 >= 3 and y2 - y1 >= 3:
                boxes.append([x1, y1, x2, y2, score])
    return nms(boxes, 0.3)


def nms(boxes, iou_thresh=0.3):
    if not boxes:
        return []
    boxes = np.array(boxes, dtype=np.float32)
    order = boxes[:, 4].argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(boxes[i].tolist())
        if order.size == 1:
            break
        ious = box_iou(boxes[i:i + 1, :4], boxes[order[1:], :4])[0]
        order = order[1:][ious < iou_thresh]
    return keep


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-6, None)


@torch.no_grad()
def evaluate(model, data_dir, split, device, score_thresh=0.2):
    dataset = TextGridDataset(data_dir, split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    hit = total = 0
    model.eval()
    for images, _, image_names in tqdm(loader, desc="validate"):
        pred_boxes = decode_output(model(images.to(device))[0], score_thresh)
        ann = json.loads((Path(data_dir) / "annotations" / f"{Path(image_names[0]).stem}.json").read_text(encoding="utf-8"))
        gt = []
        sx = IMG_SIZE / ann["width"]
        sy = IMG_SIZE / ann["height"]
        for x1, y1, x2, y2 in ann["boxes"]:
            gt.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
        total += len(gt)
        if gt and pred_boxes:
            hit += int((box_iou(np.array(gt), np.array(pred_boxes)[:, :4]).max(axis=1) >= 0.3).sum())
    return hit / max(1, total)


def train(data_dir, out_dir, epochs=8, batch_size=32, lr=0.001, workers=0, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = LightTextDetector().to(device)
    loader = DataLoader(TextGridDataset(data_dir, "train"), batch_size=batch_size, shuffle=True, num_workers=workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_recall = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets, _ in tqdm(loader, desc=f"epoch {epoch}/{epochs}"):
            images = images.to(device)
            targets = targets.to(device)
            loss = detection_loss(model(images), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        recall = evaluate(model, data_dir, "val", device)
        print(f"epoch={epoch} loss={total_loss / max(1, len(loader)):.4f} val_recall@0.3={recall:.4f}")
        ckpt = {"model": model.state_dict(), "epoch": epoch, "recall": recall, "img_size": IMG_SIZE, "grid": GRID}
        torch.save(ckpt, out_dir / "last.pt")
        if recall > best_recall:
            best_recall = recall
            torch.save(ckpt, out_dir / "best.pt")
    return out_dir / "best.pt"


def load_model(checkpoint, device):
    model = LightTextDetector().to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def draw_boxes(image, boxes, scores=None, color=(255, 0, 0), label="text"):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        caption = label if scores is None else f"{label} {float(scores[i]):.2f}"
        draw.text((x1, max(0, y1 - 18)), caption, fill=color, font=font)
    return image


@torch.no_grad()
def predict(checkpoint, input_path, out_dir, score_thresh=0.2, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(checkpoint, device)
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS) if input_path.is_dir() else [input_path]
    for image_path in tqdm(images, desc="predict"):
        image = Image.open(image_path).convert("RGB")
        original = image.copy()
        pred = model(F.to_tensor(image.resize((IMG_SIZE, IMG_SIZE))).unsqueeze(0).to(device))[0]
        boxes = decode_output(pred, score_thresh)
        sx = original.width / IMG_SIZE
        sy = original.height / IMG_SIZE
        scaled = [[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2, _ in boxes]
        scores = [b[4] for b in boxes]
        draw_boxes(original, scaled, scores, color=(255, 0, 0)).save(out_dir / image_path.name)


def visualize_labels(data_dir, out_dir, split="val", limit=24, seed=42):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [line.strip() for line in (data_dir / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(items)
    for image_name in tqdm(items[:limit], desc="visualize labels"):
        image = Image.open(data_dir / "images" / image_name).convert("RGB")
        ann = json.loads((data_dir / "annotations" / f"{Path(image_name).stem}.json").read_text(encoding="utf-8"))
        draw_boxes(image, ann["boxes"], color=(0, 255, 0), label="gt").save(out_dir / image_name)


def make_contact_sheet(image_dir, out_file, cols=4, thumb_width=360):
    image_dir = Path(image_dir)
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        return
    thumbs = []
    for path in images:
        im = Image.open(path).convert("RGB")
        ratio = thumb_width / im.width
        thumbs.append(im.resize((thumb_width, max(1, int(im.height * ratio)))))
    rows = (len(thumbs) + cols - 1) // cols
    row_heights = [max(im.height for im in thumbs[r * cols:(r + 1) * cols]) for r in range(rows)]
    sheet = Image.new("RGB", (cols * thumb_width, sum(row_heights)), "white")
    y = 0
    for r in range(rows):
        x = 0
        for im in thumbs[r * cols:(r + 1) * cols]:
            sheet.paste(im, (x, y))
            x += thumb_width
        y += row_heights[r]
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_file)


def main():
    parser = argparse.ArgumentParser(description="BJTU text detection training and visualization")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--zip", required=True)
    p.add_argument("--out", default="data")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("train")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/text_detector")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default=None)

    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", default="runs/text_detector/best.pt")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="runs/text_detector/predict")
    p.add_argument("--score", type=float, default=0.2)
    p.add_argument("--device", default=None)

    p = sub.add_parser("visualize-labels")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/text_detector/labels")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sheet", default="runs/text_detector/labels_sheet.jpg")

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_data(args.zip, args.out, args.seed, args.val_ratio)
    elif args.cmd == "train":
        train(args.data, args.out, args.epochs, args.batch_size, args.lr, args.workers, args.device)
    elif args.cmd == "predict":
        predict(args.checkpoint, args.input, args.out, args.score, args.device)
    elif args.cmd == "visualize-labels":
        visualize_labels(args.data, args.out, args.split, args.limit, args.seed)
        make_contact_sheet(args.out, args.sheet)
        print(f"saved visualizations to {args.out} and {args.sheet}")


if __name__ == "__main__":
    main()
