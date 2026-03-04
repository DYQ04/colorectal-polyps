import torch


@torch.no_grad()
def batch_metrics_from_logits(logits, targets, threshold=0.5, eps=1e-6):
    """
    logits: [B, 1, H, W]
    targets: [B, 1, H, W]
    return: dict with dice, iou, mae
    """
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    probs_flat = probs.view(probs.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    pred_sum = preds_flat.sum(dim=1)
    target_sum = targets_flat.sum(dim=1)

    dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (pred_sum + target_sum - intersection + eps)
    mae = torch.abs(probs_flat - targets_flat).mean(dim=1)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "mae": mae.mean().item(),
    }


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