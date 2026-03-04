import os
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from models.unet_baseline import UNetBaseline
from models.unet_mccb import UNetMCCB
from models.unet_agff import UNetAGFF
from models.unet_mca import MCAUNet


# =========================================================
# 1. 基本配置（你只需要主要改这里）
# =========================================================
DATASET_DIR = Path(r"E:\research\2.Project\First Author\8.CVxirou\data\dataset")
SPLIT = "val"   # 推荐先看 val

IMAGE_SIZE = 352
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 你各个模型的 best.pth 路径
CKPT_BASELINE = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\baseline_v1\best.pth")
CKPT_MCCB     = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\mccb_v1\best.pth")
CKPT_AGFF     = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\agff_v1\best.pth")
CKPT_MCA      = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\mca_v1\best.pth")

OUTPUT_DIR = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\visual_compare")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 选择多少张图来画
NUM_SAMPLES = 5

# 是否随机抽样
RANDOM_SAMPLE = False
SEED = 42


# =========================================================
# 2. 工具函数
# =========================================================
def load_image_rgb(img_path, image_size=352):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    return img, img_resized


def load_mask(mask_path, image_size=352):
    msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if msk is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    msk_resized = cv2.resize(msk, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    msk_bin = (msk_resized > 127).astype(np.uint8)
    return msk, msk_bin


def preprocess_for_model(img_rgb_resized):
    """
    与你当前 dataloader 逻辑大致一致：
    Normalize(mean=0,std=1,max_pixel_value=255)
    => 本质相当于缩放到 0~1
    """
    x = img_rgb_resized.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    x = torch.from_numpy(x).unsqueeze(0)  # [1, 3, H, W]
    return x


def load_checkpoint_model(model, ckpt_path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()
    return model


@torch.no_grad()
def predict_mask(model, img_rgb_resized, threshold=0.5):
    x = preprocess_for_model(img_rgb_resized).to(DEVICE)
    logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    pred = (prob > threshold).astype(np.uint8)
    return prob, pred


def make_overlay(image_rgb, mask_bin, color=(255, 0, 0), alpha=0.4):
    """
    在原图上叠加二值mask
    color: RGB
    """
    overlay = image_rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32).reshape(1, 1, 3)

    mask_3c = np.repeat(mask_bin[:, :, None], 3, axis=2).astype(bool)
    overlay[mask_3c] = overlay[mask_3c] * (1 - alpha) + color_arr.reshape(-1)[0:3].repeat(mask_3c.sum() // 3 if mask_3c.sum() >= 3 else 1)[:mask_3c.sum()].reshape(-1)
    # 上面这种写法不稳，下面直接重写
    overlay = image_rgb.copy().astype(np.float32)
    for c in range(3):
        overlay[:, :, c] = np.where(
            mask_bin > 0,
            overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
            overlay[:, :, c]
        )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def draw_contour(image_rgb, mask_bin, color=(0, 255, 0), thickness=2):
    """
    在原图上画轮廓
    """
    vis = image_rgb.copy()
    contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    cv2.drawContours(vis, contours, -1, color[::-1], thickness)  # RGB转BGR
    vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return vis


def safe_load_model(model_name, ckpt_path):
    if not ckpt_path.exists():
        print(f"[Warning] checkpoint not found: {ckpt_path}")
        return None

    if model_name == "baseline":
        model = UNetBaseline(in_channels=3, num_classes=1, base_channels=32, bilinear=True)
    elif model_name == "mccb":
        model = UNetMCCB(in_channels=3, num_classes=1, base_channels=32, bilinear=True)
    elif model_name == "agff":
        model = UNetAGFF(in_channels=3, num_classes=1, base_channels=32, bilinear=True)
    elif model_name == "mca":
        model = MCAUNet(in_channels=3, num_classes=1, base_channels=32, bilinear=True)
    else:
        raise ValueError(model_name)

    return load_checkpoint_model(model, ckpt_path)


# =========================================================
# 3. 主流程
# =========================================================
def main():
    random.seed(SEED)

    img_dir = DATASET_DIR / SPLIT / "images"
    mask_dir = DATASET_DIR / SPLIT / "masks"

    image_paths = sorted(
        list(img_dir.glob("*.png")) +
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.bmp")) +
        list(img_dir.glob("*.tif")) +
        list(img_dir.glob("*.tiff"))
    )

    if len(image_paths) == 0:
        raise ValueError(f"No images found in {img_dir}")

    if RANDOM_SAMPLE:
        image_paths = random.sample(image_paths, min(NUM_SAMPLES, len(image_paths)))
    else:
        image_paths = image_paths[:NUM_SAMPLES]

    print(f"Using {len(image_paths)} images from: {img_dir}")

    # 加载模型
    model_baseline = safe_load_model("baseline", CKPT_BASELINE)
    model_mccb = safe_load_model("mccb", CKPT_MCCB)
    model_agff = safe_load_model("agff", CKPT_AGFF)
    model_mca = safe_load_model("mca", CKPT_MCA)

    model_dict = {
        "Baseline": model_baseline,
        "MCCB": model_mccb,
        "AGFF": model_agff,
        "MCA-UNet": model_mca,
    }

    # 列数固定：原图 | GT | Baseline | MCCB | AGFF | MCA
    n_rows = len(image_paths)
    n_cols = 6

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Image", "GT", "Baseline", "MCCB", "AGFF", "MCA-UNet"]
    for c in range(n_cols):
        axes[0, c].set_title(col_titles[c], fontsize=12)

    for r, img_path in enumerate(image_paths):
        stem = img_path.stem
        mask_path = mask_dir / f"{stem}.png"
        if not mask_path.exists():
            print(f"[Skip] mask not found for {img_path.name}")
            continue

        _, img_resized = load_image_rgb(img_path, IMAGE_SIZE)
        _, gt_mask = load_mask(mask_path, IMAGE_SIZE)

        # 原图
        axes[r, 0].imshow(img_resized)
        axes[r, 0].axis("off")

        # GT：用绿色轮廓叠加
        gt_vis = draw_contour(img_resized, gt_mask, color=(0, 255, 0), thickness=2)
        axes[r, 1].imshow(gt_vis)
        axes[r, 1].axis("off")

        # 各模型预测：用红色轮廓叠加
        model_list = ["Baseline", "MCCB", "AGFF", "MCA-UNet"]
        for idx, name in enumerate(model_list, start=2):
            model = model_dict[name]
            if model is None:
                axes[r, idx].imshow(img_resized)
                axes[r, idx].text(
                    0.5, 0.5, "No ckpt", fontsize=12, color="red",
                    ha="center", va="center", transform=axes[r, idx].transAxes
                )
                axes[r, idx].axis("off")
                continue

            prob, pred = predict_mask(model, img_resized, threshold=0.5)

            # 你可以二选一：
            # 1) 轮廓图（更像论文）
            pred_vis = draw_contour(img_resized, pred, color=(255, 0, 0), thickness=2)

            # 2) 如果你更想要半透明覆盖，把上面一行替换成：
            # pred_vis = make_overlay(img_resized, pred, color=(255, 0, 0), alpha=0.4)

            axes[r, idx].imshow(pred_vis)
            axes[r, idx].axis("off")

        # 每行左侧标注文件名
        axes[r, 0].text(
            -0.08, 0.5, stem,
            transform=axes[r, 0].transAxes,
            fontsize=10, va="center", ha="right", rotation=90
        )

    plt.tight_layout()
    save_path = OUTPUT_DIR / f"compare_{SPLIT}_{NUM_SAMPLES}samples.png"
    plt.savefig(str(save_path), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved comparison figure to: {save_path}")


if __name__ == "__main__":
    main()