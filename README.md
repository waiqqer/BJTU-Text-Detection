# 基于CNN的校园场景文字检测

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)

> 计算机视觉基础课程实验 — 交大视觉印象数据集文字检测

## 项目简介

本项目基于"交大视觉印象数据集2026"，实现了一个轻量级CNN文字检测模型。模型采用网格回归思想（类似YOLO），将图片划分为 7×7 网格，每个网格直接回归文字区域的存在概率与边界框参数，实现端到端的文字检测。

- **模型类型**：轻量级全卷积网格检测网络（LightTextDetector）
- **输入尺寸**：224 × 224
- **最佳性能**：验证集 recall@0.3 = **0.6982**
- **训练环境**：CPU（PyTorch 2.6.0）

## 环境要求

- Python >= 3.8
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- Pillow >= 9.0.0
- numpy >= 1.24.0
- tqdm >= 4.65.0

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/waiqqer/BJTU-Text-Detection
cd BJTU-Text-Detection
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 准备数据集

下载数据集 `交大视觉印象数据集2026.zip`，放置到项目根目录，然后运行：

```bash
python src/text_detection.py prepare --zip "交大视觉印象数据集2026.zip" --out data
```

此命令会：
- 从压缩包提取图片和JSON标注
- 将多边形标注转换为外接矩形框
- 划分训练集（1246张）和验证集（219张）

### 4. 训练模型

```bash
python src/text_detection.py train --data data --out checkpoints --epochs 8 --batch-size 32
```

训练过程中会自动保存最佳模型到 `checkpoints/best.pt`。

### 5. 生成检测结果

使用训练好的模型对图片进行文字检测：

```bash
python src/text_detection.py predict --checkpoint checkpoints/best.pt --input data/images --out results/predict --score 0.2
```

### 6. 可视化标注

生成人工标注和检测结果的对照图：

```bash
# 人工标注可视化（绿色框）
python src/text_detection.py visualize-labels --data data --out results/labels --limit 24 --sheet results/labels_sheet.jpg

# 模型预测可视化已包含在 predict 命令中
```

## 项目结构

```
BJTU-Text-Detection/
├── src/
│   └── text_detection.py          # 完整源代码（数据准备 / 训练 / 预测 / 可视化）
├── checkpoints/
│   └── best.pt                     # 训练好的最佳模型（recall@0.3 = 0.6982）
├── results/
│   ├── labels_sheet.jpg            # 24张人工标注拼图（绿色框）
│   ├── predict_final_sheet.jpg     # 24张模型预测拼图（红色框）
│   └── demo_samples/               # 演示样例图片（5张）
├── requirements.txt                # Python依赖列表
├── .gitignore                      # Git忽略规则
└── README.md                       # 本文件
```

## 模型架构

```
输入图片 224×224×3
    ↓
Conv(3→32) + BN + ReLU + MaxPool
Conv(32→64) + BN + ReLU + MaxPool
Conv(64→128) + BN + ReLU + MaxPool
Conv(128→256) + BN + ReLU + MaxPool
Conv(256→512) + BN + ReLU + MaxPool
    ↓（特征图 7×7×512）
Conv(512→256) + ReLU
Conv(256→36)   # 7×7网格，每格预测：obj_prob + (tx, ty, tw, th, conf)
    ↓
解码 + NMS → 最终检测框
```

损失函数：

$$
\mathcal{L} = \mathcal{L}_{obj} + 5(\mathcal{L}_{xy} + \mathcal{L}_{wh}) + \mathcal{L}_{conf}
$$

## 训练结果

| Epoch | 训练损失 | 验证 recall@0.3 |
|:-----:|---------:|:---------------:|
| 1 | 1.2149 | 0.3604 |
| 2 | 0.8494 | 0.4955 |
| 3 | 0.6601 | 0.4595 |
| 4 | 0.5714 | 0.6486 |
| 5 | 0.4788 | 0.5495 |
| **6** | **0.4185** | **0.6982** |
| 7 | 0.3348 | 0.6757 |
| 8 | 0.2839 | 0.6351 |

最佳模型在 epoch 6 保存。

## 结果展示

### 人工标注 vs 模型预测

<p align="center">
  <img src="results/labels_sheet.jpg" width="45%" alt="人工标注"/>
  &nbsp;&nbsp;
  <img src="results/predict_final_sheet.jpg" width="45%" alt="模型预测"/>
</p>

- **左图**：人工标注（绿色框）
- **右图**：模型预测（红色框）

## 演示视频

📹 **测试过程演示视频**：
- [Release 页面](https://github.com/waiqqer/BJTU-Text-Detection/releases/tag/v1.0)

视频内容包括：
1. 单张图片文字检测演示
2. 批量图片预测过程
3. 检测结果可视化展示
4. 不同置信度阈值的效果对比
5. 典型成功案例与失败案例分析

> 视频仅包含测试/推理过程，不包含训练过程。
>

## 注意事项

1. **数据集**：由于数据集文件较大（约6.5GB），未包含在仓库中，请自行下载后按"快速开始"步骤准备
2. **模型权重**：`checkpoints/best.pt` 约11MB，可直接下载使用
3. **CPU训练**：本项目在CPU环境下完成训练，若使用GPU可大幅提升训练速度

## 改进方向

- [ ] 采用ResNet/MobileNet等更深骨干网络
- [ ] 引入多尺度预测（FPN结构）改善小文字检测
- [ ] 使用数据增强提升泛化能力
- [ ] 加载ImageNet预训练权重加速收敛
- [ ] 对比YOLOv5、Faster R-CNN等成熟检测器



## License

本项目仅用于课程学习交流。
