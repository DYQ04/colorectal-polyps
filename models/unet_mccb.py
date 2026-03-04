import torch
import torch.nn as nn
import torch.nn.functional as F


class MCCB(nn.Module):
    """
    Multi-scale Context Convolution Block
    分支1: 标准 3x3 卷积
    分支2: 空洞 3x3 卷积 (dilation=2)
    融合后用 1x1 卷积压缩通道
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.fuse(x)
        return x


class DownMCCB(nn.Module):
    """MaxPool + MCCB"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            MCCB(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


class UpMCCB(nn.Module):
    """Upsample + concat + MCCB"""
    def __init__(self, in_channels, skip_channels, out_channels, bilinear=True):
        super().__init__()
        self.bilinear = bilinear

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)

        self.conv = MCCB(in_channels + skip_channels, out_channels)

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

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNetMCCB(nn.Module):
    """
    U-Net + MCCB
    仅把原来的 DoubleConv 替换成 MCCB
    """
    def __init__(self, in_channels=3, num_classes=1, base_channels=32, bilinear=True):
        super().__init__()

        self.inc = MCCB(in_channels, base_channels)                    # 32
        self.down1 = DownMCCB(base_channels, base_channels * 2)        # 64
        self.down2 = DownMCCB(base_channels * 2, base_channels * 4)    # 128
        self.down3 = DownMCCB(base_channels * 4, base_channels * 8)    # 256
        self.down4 = DownMCCB(base_channels * 8, base_channels * 16)   # 512

        self.up1 = UpMCCB(base_channels * 16, base_channels * 8, base_channels * 8, bilinear)
        self.up2 = UpMCCB(base_channels * 8, base_channels * 4, base_channels * 4, bilinear)
        self.up3 = UpMCCB(base_channels * 4, base_channels * 2, base_channels * 2, bilinear)
        self.up4 = UpMCCB(base_channels * 2, base_channels, base_channels, bilinear)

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
    model = UNetMCCB(in_channels=3, num_classes=1, base_channels=32)
    x = torch.randn(2, 3, 352, 352)
    y = model(x)
    print("output shape:", y.shape)