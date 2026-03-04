import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """标准 U-Net 双卷积块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduction = max(1, reduction)
        hidden = max(channels // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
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
    Attention-Guided Feature Fusion
    对 skip feature 做通道 + 空间注意力，再与 decoder feature 拼接
    """
    def __init__(self, skip_channels):
        super().__init__()
        self.ca = ChannelAttention(skip_channels, reduction=8)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, decoder_feat, skip_feat):
        skip_feat = self.ca(skip_feat)
        skip_feat = self.sa(skip_feat)
        fused = torch.cat([skip_feat, decoder_feat], dim=1)
        return fused


class Down(nn.Module):
    """MaxPool + DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


class UpAGFF(nn.Module):
    """
    上采样 + AGFF + DoubleConv
    """
    def __init__(self, in_channels, skip_channels, out_channels, bilinear=True):
        super().__init__()
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)

        self.agff = AGFF(skip_channels=skip_channels)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x1, x2):
        """
        x1: decoder feature
        x2: encoder skip feature
        """
        x1 = self.up(x1)

        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)

        x1 = F.pad(
            x1,
            [diff_x // 2, diff_x - diff_x // 2,
             diff_y // 2, diff_y - diff_y // 2]
        )

        x = self.agff(x1, x2)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNetAGFF(nn.Module):
    """
    U-Net + AGFF
    保留原始 DoubleConv，只在特征融合阶段引入 AGFF
    """
    def __init__(self, in_channels=3, num_classes=1, base_channels=32, bilinear=True):
        super().__init__()

        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        self.up1 = UpAGFF(base_channels * 16, base_channels * 8, base_channels * 8, bilinear)
        self.up2 = UpAGFF(base_channels * 8, base_channels * 4, base_channels * 4, bilinear)
        self.up3 = UpAGFF(base_channels * 4, base_channels * 2, base_channels * 2, bilinear)
        self.up4 = UpAGFF(base_channels * 2, base_channels, base_channels, bilinear)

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

        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    model = UNetAGFF(in_channels=3, num_classes=1, base_channels=32)
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print("output shape:", y.shape)