import time
import random
import csv
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

from polyp_dataloader import get_loaders
from models.unet_baseline import UNetBaseline
from utils.losses import BCEDiceLoss


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


@torch.no_grad()
def batch_metrics_from_logits(logits, targets, threshold=0.5, eps=1e-6, beta2=0.3):
    """
    训练期可直接计算的一组常用分割指标：
    - dice
    - iou
    - mae
    - precision
    - recall
    - specificity
    - accuracy
    - f_beta   （标准 F_beta，不是论文里的 weighted F^w_beta）
    """
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds_flat = preds.view(preds.size(0), -1)
    probs_flat = probs.view(probs.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    tp = (preds_flat * targets_flat).sum(dim=1)
    fp = (preds_flat * (1 - targets_flat)).sum(dim=1)
    fn = ((1 - preds_flat) * targets_flat).sum(dim=1)
    tn = ((1 - preds_flat) * (1 - targets_flat)).sum(dim=1)

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    mae = torch.abs(probs_flat - targets_flat).mean(dim=1)

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    # 标准 F_beta（不是 weighted F^w_beta）
    f_beta = (1 + beta2) * precision * recall / (beta2 * precision + recall + eps)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "mae": mae.mean().item(),
        "precision": precision.mean().item(),
        "recall": recall.mean().item(),
        "specificity": specificity.mean().item(),
        "accuracy": accuracy.mean().item(),
        "f_beta": f_beta.mean().item(),
    }


def save_checkpoint(state, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, save_path)


def save_history_csv(history, csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if len(history) == 0:
        return

    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_one_epoch(model, loader, criterion, optimizer, device, max_train_batches=100):
    model.train()

    meters = {
        "loss": AverageMeter(),
        "dice": AverageMeter(),
        "iou": AverageMeter(),
        "mae": AverageMeter(),
        "precision": AverageMeter(),
        "recall": AverageMeter(),
        "specificity": AverageMeter(),
        "accuracy": AverageMeter(),
        "f_beta": AverageMeter(),
    }

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)

        loss, bce_loss, dice_loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        metrics = batch_metrics_from_logits(logits, masks)

        bs = images.size(0)
        meters["loss"].update(loss.item(), bs)
        for k in metrics:
            meters[k].update(metrics[k], bs)

        if batch_idx == 0:
            print(
                f"[Train Debug] batch={batch_idx}, "
                f"images={tuple(images.shape)}, "
                f"masks={tuple(masks.shape)}, "
                f"loss={loss.item():.4f}, "
                f"bce={bce_loss.item():.4f}, "
                f"dice_loss={dice_loss.item():.4f}, "
                f"dice={metrics['dice']:.4f}, "
                f"iou={metrics['iou']:.4f}, "
                f"prec={metrics['precision']:.4f}, "
                f"rec={metrics['recall']:.4f}"
            )

        if batch_idx >= max_train_batches - 1:
            break

    return {k: v.avg for k, v in meters.items()}


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, max_val_batches=20):
    model.eval()

    meters = {
        "loss": AverageMeter(),
        "dice": AverageMeter(),
        "iou": AverageMeter(),
        "mae": AverageMeter(),
        "precision": AverageMeter(),
        "recall": AverageMeter(),
        "specificity": AverageMeter(),
        "accuracy": AverageMeter(),
        "f_beta": AverageMeter(),
    }

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss, _, _ = criterion(logits, masks)

        metrics = batch_metrics_from_logits(logits, masks)

        bs = images.size(0)
        meters["loss"].update(loss.item(), bs)
        for k in metrics:
            meters[k].update(metrics[k], bs)

        if batch_idx == 0:
            print(
                f"[Val Debug] batch={batch_idx}, "
                f"images={tuple(images.shape)}, "
                f"masks={tuple(masks.shape)}, "
                f"loss={loss.item():.4f}, "
                f"dice={metrics['dice']:.4f}, "
                f"iou={metrics['iou']:.4f}, "
                f"prec={metrics['precision']:.4f}, "
                f"rec={metrics['recall']:.4f}"
            )

        if batch_idx >= max_val_batches - 1:
            break

    return {k: v.avg for k, v in meters.items()}


def main():
    # ================= 可改参数 =================
    dataset_dir = r"E:\research\2.Project\First Author\8.CVxirou\data\dataset"
    save_dir = Path(r"E:\research\2.Project\First Author\8.CVxirou\Outputs\baseline_v1")

    image_size = 352
    batch_size = 2
    num_workers = 0
    epochs = 100
    lr = 1e-4
    weight_decay = 1e-4
    seed = 42
    base_channels = 32

    max_train_batches = 100
    max_val_batches = 20
    # ===========================================

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dataset_dir = Path(dataset_dir)
    print("dataset_dir exists:", dataset_dir.exists())
    print("train images exists:", (dataset_dir / "train" / "images").exists())
    print("train masks exists:", (dataset_dir / "train" / "masks").exists())
    print("val images exists:", (dataset_dir / "val" / "images").exists())
    print("val masks exists:", (dataset_dir / "val" / "masks").exists())

    print("1. start loading data...")
    train_loader, val_loader = get_loaders(
        dataset_dir=str(dataset_dir),
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size
    )
    print("2. data loaded.")
    print("train batches:", len(train_loader))
    print("val batches:", len(val_loader))

    print("3. building model...")
    model = UNetBaseline(
        in_channels=3,
        num_classes=1,
        base_channels=base_channels
    ).to(device)
    print("4. model built.")

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_dice = -1.0
    history = []

    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\n===== Epoch {epoch}/{epochs} =====")

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_train_batches=max_train_batches
        )

        val_stats = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            max_val_batches=max_val_batches
        )

        elapsed = time.time() - start_time

        log_str = (
            f"Epoch [{epoch:03d}/{epochs:03d}] | "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_stats['loss']:.4f}, "
            f"train_dice={train_stats['dice']:.4f}, "
            f"train_iou={train_stats['iou']:.4f}, "
            f"train_mae={train_stats['mae']:.4f}, "
            f"train_prec={train_stats['precision']:.4f}, "
            f"train_rec={train_stats['recall']:.4f}, "
            f"train_spec={train_stats['specificity']:.4f}, "
            f"train_acc={train_stats['accuracy']:.4f}, "
            f"train_fbeta={train_stats['f_beta']:.4f} | "
            f"val_loss={val_stats['loss']:.4f}, "
            f"val_dice={val_stats['dice']:.4f}, "
            f"val_iou={val_stats['iou']:.4f}, "
            f"val_mae={val_stats['mae']:.4f}, "
            f"val_prec={val_stats['precision']:.4f}, "
            f"val_rec={val_stats['recall']:.4f}, "
            f"val_spec={val_stats['specificity']:.4f}, "
            f"val_acc={val_stats['accuracy']:.4f}, "
            f"val_fbeta={val_stats['f_beta']:.4f} | "
            f"time={elapsed:.1f}s"
        )
        print(log_str)

        epoch_record = {
            "epoch": epoch,
            "lr": current_lr,

            "train_loss": train_stats["loss"],
            "train_dice": train_stats["dice"],
            "train_iou": train_stats["iou"],
            "train_mae": train_stats["mae"],
            "train_precision": train_stats["precision"],
            "train_recall": train_stats["recall"],
            "train_specificity": train_stats["specificity"],
            "train_accuracy": train_stats["accuracy"],
            "train_f_beta": train_stats["f_beta"],

            "val_loss": val_stats["loss"],
            "val_dice": val_stats["dice"],
            "val_iou": val_stats["iou"],
            "val_mae": val_stats["mae"],
            "val_precision": val_stats["precision"],
            "val_recall": val_stats["recall"],
            "val_specificity": val_stats["specificity"],
            "val_accuracy": val_stats["accuracy"],
            "val_f_beta": val_stats["f_beta"],

            "time_sec": elapsed,
        }
        history.append(epoch_record)

        # save last
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_dice": best_dice,
                "history": history,
                "config": {
                    "dataset_dir": str(dataset_dir),
                    "save_dir": str(save_dir),
                    "image_size": image_size,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "epochs": epochs,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "seed": seed,
                    "base_channels": base_channels,
                    "max_train_batches": max_train_batches,
                    "max_val_batches": max_val_batches,
                }
            },
            save_dir / "last.pth"
        )

        # save best
        if val_stats["dice"] > best_dice:
            best_dice = val_stats["dice"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_dice": best_dice,
                    "history": history,
                    "config": {
                        "dataset_dir": str(dataset_dir),
                        "save_dir": str(save_dir),
                        "image_size": image_size,
                        "batch_size": batch_size,
                        "num_workers": num_workers,
                        "epochs": epochs,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "seed": seed,
                        "base_channels": base_channels,
                        "max_train_batches": max_train_batches,
                        "max_val_batches": max_val_batches,
                    }
                },
                save_dir / "best.pth"
            )
            print(f"[Saved Best] epoch={epoch}, val_dice={best_dice:.4f}")

        # save csv each epoch
        save_history_csv(history, save_dir / "history.csv")

    print(f"\nTraining finished. Best val dice = {best_dice:.4f}")
    print(f"Checkpoints saved to: {save_dir}")


if __name__ == "__main__":
    main()