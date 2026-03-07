# colorectal-polyps
# MCA-UNet: Multi-scale Context and Attention U-Net for Polyp Segmentation

<img width="5750" height="3808" alt="compare_val_4samples" src="https://github.com/user-attachments/assets/31906cfd-2535-4c7b-be9b-f5883b3d0d50" />


本项目面向**结直肠息肉图像分割**任务，在经典 U-Net 的基础上引入两个改进模块：

* **MCCB**：Multi-scale Context Convolution Block
* **AGFF**：Attention-Guided Feature Fusion

最终模型命名为 **MCA-UNet**，整体思路是通过多尺度上下文建模和注意力引导特征融合，提升模型对息肉区域的表征能力，尤其针对以下几类常见困难场景：

* 息肉形状差异大
* 息肉与背景对比度低
* 边界模糊
* skip connection 直接拼接带来的背景噪声
* 浅层细节与深层语义之间存在不匹配

---

## 1. Project Overview

本项目目前包含 4 组模型，用于完整的消融实验：

* **U-Net (baseline)**
* **U-Net + MCCB**
* **U-Net + AGFF**
* **MCA-UNet (MCCB + AGFF)**

这样设计的目的不是单纯“堆模块”，而是希望把问题拆开，分别验证：

1. 多尺度上下文模块是否有效
2. 注意力引导融合模块是否有效
3. 两者联合后是否能进一步提升分割表现

---

## 2. Repository Structure

```bash
xirou/
├── models/
│   ├── __init__.py
│   ├── unet_baseline.py
│   ├── unet_mccb.py
│   ├── unet_agff.py
│   └── unet_mca.py
├── utils/
│   ├── __init__.py
│   ├── losses.py
│   └── metrics.py
├── polyp_dataloader.py
├── train_baseline.py
├── train_mccb.py
├── train_agff.py
└── train_mca.py
```

各文件说明如下：

* `polyp_dataloader.py`
  数据读取与增强，负责构建 `train_loader` 和 `val_loader`

* `models/unet_baseline.py`
  标准 U-Net baseline

* `models/unet_mccb.py`
  在 U-Net 基础上引入 MCCB

* `models/unet_agff.py`
  在 U-Net 基础上引入 AGFF

* `models/unet_mca.py`
  最终模型 MCA-UNet，同时包含 MCCB 和 AGFF

* `utils/losses.py`
  损失函数，当前使用 BCE + Dice 组合损失

* `utils/metrics.py`
  评价指标，当前实现 Dice / IoU / MAE

* `train_baseline.py` / `train_mccb.py` / `train_agff.py` / `train_mca.py`
  分别对应四组模型的训练脚本

---

## 3. Dataset

当前代码默认读取如下目录结构：

```bash
dataset/
├── train/
│   ├── images/
│   └── masks/
└── val/
    ├── images/
    └── masks/
```

其中：

* `images/` 存放原始图像
* `masks/` 存放对应标注 mask
* 图像与 mask 文件名需要一一对应

例如：

```bash
train/images/clinicdb_000900.png
train/masks/clinicdb_000900.png
```

当前项目主要围绕公开息肉分割数据展开，已整理为统一训练格式后使用。

---

## 4. Environment

建议环境：

* Python 3.9+
* PyTorch 2.x
* torchvision
* opencv-python
* albumentations
* numpy
* matplotlib

可以根据自己环境手动安装，或参考下面命令：

```bash
pip install torch torchvision
pip install opencv-python albumentations numpy matplotlib
```

---

## 5. Training

### 5.1 Train baseline

```bash
python train_baseline.py
```

### 5.2 Train U-Net + MCCB

```bash
python train_mccb.py
```

### 5.3 Train U-Net + AGFF

```bash
python train_agff.py
```

### 5.4 Train MCA-UNet

```bash
python train_mca.py
```


## 6. Acknowledgment

本项目基于 U-Net 分割框架进行扩展，感谢相关公开数据集与开源社区提供的基础支持。

如果这个项目对你有帮助，欢迎 star。
