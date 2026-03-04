import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from pathlib import Path
import glob


class PolypMergedDataset(Dataset):
    def __init__(self, root_dir, split="train", image_size=352):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size

        img_dir = self.root_dir / split / "images"
        msk_dir = self.root_dir / split / "masks"

        self.image_paths = sorted(
            sum([glob.glob(str(img_dir / ext)) for ext in ["*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff"]], [])
        )
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in: {img_dir}")

        self.mask_dir = msk_dir

        if split == "train":
            self.tf = A.Compose([
                # 多尺度训练：随机缩放，再resize回352
                A.RandomScale(scale_limit=(-0.25, 0.25), p=0.5),

                # 随机旋转/翻转
                A.Rotate(limit=30, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),

                # 最终统一尺寸
                A.Resize(image_size, image_size),

                # 归一化：等价于 /255 -> [0,1]
                A.Normalize(mean=(0,0,0), std=(1,1,1), max_pixel_value=255.0)
            ])
        else:
            self.tf = A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(mean=(0,0,0), std=(1,1,1), max_pixel_value=255.0)
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = Path(self.image_paths[idx])
        # mask 名字：前缀_编号.png（我们脚本就是这么存的）
        # 规则：与图片同 stem
        mask_path = self.mask_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        msk = (msk > 127).astype(np.float32)  # 转 0/1

        out = self.tf(image=img, mask=msk)
        img = torch.from_numpy(out["image"]).permute(2,0,1).float()     # [3,H,W]
        msk = torch.from_numpy(out["mask"]).unsqueeze(0).float()        # [1,H,W]
        return img, msk


def get_loaders(dataset_dir, batch_size=8, num_workers=4, image_size=352):
    train_ds = PolypMergedDataset(dataset_dir, "train", image_size=image_size)
    val_ds   = PolypMergedDataset(dataset_dir, "val", image_size=image_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True, drop_last=False)
    return train_loader, val_loader