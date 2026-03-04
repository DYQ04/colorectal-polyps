# xirou/models/unet_mca.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# (1) MCCB: Multi-scale Context Convolution Block
# -------------------------
class MCCB(nn.Module):
    """
    Branch1: 3x3 conv
    Branch2: 3x3 dilated conv (dilation=2)
    Fuse: concat -> 1x1 conv
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x = torch.cat([x1, x2], dim=1)
        return self.fuse(x)


# -------------------------
# (2) AGFF: Attention-Guided Feature Fusion
# -------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduction = max(1, reduction)
        hidden = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.avg_pool(x)
        attn = self.mlp(attn)
        attn = self.sigmoid(attn)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_map, max_map], dim=1)
        attn = self.conv(attn)
        attn = self.sigmoid(attn)
        return x * attn


class AGFF(nn.Module):
    """
    Apply attention on skip feature, then concat(skip, decoder)
    """
    def __init__(self, skip_channels):
        super().__init__()
        self.ca = ChannelAttention(skip_channels, reduction=8)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, decoder_feat, skip_feat):
        skip_feat = self.ca(skip_feat)
        skip_feat = self.sa(skip_feat)
        return torch.cat([skip_feat, decoder_feat], dim=1)


# -------------------------
# (3) U-Net blocks with MCCB + AGFF
# -------------------------
class DownMCA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            MCCB(in_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class UpMCA(nn.Module):
    """
    Upsample -> AGFF(skip attention + concat) -> MCCB
    """
    def __init__(self, in_channels, skip_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)

        self.agff = AGFF(skip_channels=skip_channels)
        self.conv = MCCB(in_channels + skip_channels, out_channels)

    def forward(self, x_decoder, x_skip):
        x_decoder = self.up(x_decoder)

        # pad to same size
        diff_y = x_skip.size(2) - x_decoder.size(2)
        diff_x = x_skip.size(3) - x_decoder.size(3)
        x_decoder = F.pad(
            x_decoder,
            [diff_x // 2, diff_x - diff_x // 2,
             diff_y // 2, diff_y - diff_y // 2]
        )

        x = self.agff(x_decoder, x_skip)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class MCAUNet(nn.Module):
    """
    MCA-UNet = U-Net + MCCB (encoder/decoder conv blocks) + AGFF (skip fusion)
    """
    def __init__(self, in_channels=3, num_classes=1, base_channels=32, bilinear=True):
        super().__init__()
        self.inc = MCCB(in_channels, base_channels)
        self.down1 = DownMCA(base_channels, base_channels * 2)
        self.down2 = DownMCA(base_channels * 2, base_channels * 4)
        self.down3 = DownMCA(base_channels * 4, base_channels * 8)
        self.down4 = DownMCA(base_channels * 8, base_channels * 16)

        self.up1 = UpMCA(base_channels * 16, base_channels * 8, base_channels * 8, bilinear)
        self.up2 = UpMCA(base_channels * 8, base_channels * 4, base_channels * 4, bilinear)
        self.up3 = UpMCA(base_channels * 4, base_channels * 2, base_channels * 2, bilinear)
        self.up4 = UpMCA(base_channels * 2, base_channels, base_channels, bilinear)

        self.outc = OutConv(base_channels, num_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)