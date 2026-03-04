# xirou/train_mca.py
import os
import time
from pathlib import Path

import torch
import torch.optim as optim

from polyp_dataloader import get_loaders
from utils.losses import BCEDiceLoss
from utils.metrics import batch_metrics_from_logits, AverageMeter

from models.unet_mca import MCAUNet


def set_seed(seed=42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches=None):
    model.train()

    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()
    mae_meter = AverageMeter()

    for step, (imgs, masks) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(imgs)
        total_loss, _, _ = criterion(logits, masks)

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()

        metrics = batch_metrics_from_logits(logits, masks)

        bs = imgs.size(0)
        loss_meter.update(total_loss.item(), bs)
        dice_meter.update(metrics["dice"], bs)
        iou_meter.update(metrics["iou"], bs)
        mae_meter.update(metrics["mae"], bs)

    return {
        "loss": loss_meter.avg,
        "dice": dice_meter.avg,
        "iou": iou_meter.avg,
        "mae": mae_meter.avg,
    }


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, max_batches=None):
    model.eval()

    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()
    mae_meter = AverageMeter()

    for step, (imgs, masks) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(imgs)
        total_loss, _, _ = criterion(logits, masks)

        metrics = batch_metrics_from_logits(logits, masks)

        bs = imgs.size(0)
        loss_meter.update(total_loss.item(), bs)
        dice_meter.update(metrics["dice"], bs)
        iou_meter.update(metrics["iou"], bs)
        mae_meter.update(metrics["mae"], bs)

    return {
        "loss": loss_meter.avg,
        "dice": dice_meter.avg,
        "iou": iou_meter.avg,
        "mae": mae_meter.avg,
    }


def save_checkpoint(state, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(save_path))


def main():
    # --------- config (与你的小规模公平比较一致) ----------
    set_seed(42)

    dataset_dir = r"E:\research\2.Project\First Author\8.CVxirou\data\dataset"
    out_dir = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\mca_v1")

    image_size = 352
    epochs = 100
    batch_size = 2
    num_workers = 0
    base_channels = 32

    lr = 1e-4
    weight_decay = 1e-4

    max_train_batches = 100
    max_val_batches = 20

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # --------- data ----------
    train_loader, val_loader = get_loaders(
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
    )

    # --------- model ----------
    model = MCAUNet(in_channels=3, num_classes=1, base_channels=base_channels, bilinear=True)
    model.to(device)

    # --------- loss & optim ----------
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_dice = -1.0

    # --------- train ----------
    for epoch in range(1, epochs + 1):
        t0 = time.time()

        tr = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            max_batches=max_train_batches
        )
        va = validate_one_epoch(
            model, val_loader, criterion, device,
            max_batches=max_val_batches
        )

        dt = time.time() - t0
        print(
            f"[Epoch {epoch:02d}/{epochs}] "
            f"train: loss={tr['loss']:.4f}, dice={tr['dice']:.4f}, iou={tr['iou']:.4f}, mae={tr['mae']:.4f} | "
            f"val: loss={va['loss']:.4f}, dice={va['dice']:.4f}, iou={va['iou']:.4f}, mae={va['mae']:.4f} | "
            f"time={dt:.1f}s"
        )

        # save last
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_dice": va["dice"],
                "config": {
                    "image_size": image_size,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "base_channels": base_channels,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "max_train_batches": max_train_batches,
                    "max_val_batches": max_val_batches,
                    "dataset_dir": dataset_dir,
                }
            },
            out_dir / "last.pth"
        )

        # save best
        if va["dice"] > best_val_dice:
            best_val_dice = va["dice"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_dice": va["dice"],
                },
                out_dir / "best.pth"
            )
            print(f"  ✅ best updated: val_dice={best_val_dice:.4f}")

    print(f"Done. best_val_dice={best_val_dice:.4f}")
    print(f"Checkpoints saved to: {out_dir}")


if __name__ == "__main__":
    main()