"""Fully-supervised segmentation baselines.

Every baseline is wrapped to the same call signature used by the training and
evaluation loops:

    logits = model(x)        # x: (B, 3, H, W) -> (B, num_classes, H, W)

so the harness stays model-agnostic. U-Net is implemented here from the original
paper's architecture (no external dependency); the ResNet-backed models come from
torchvision and are re-wrapped to return the raw logit tensor instead of a dict.
"""

import torch
import torch.nn as nn
from torchvision.models import segmentation as tvseg


class _DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Ronneberger et al. 2015, U-Net: Convolutional Networks for Biomedical
    Image Segmentation. Encoder/decoder with skip concatenations, full
    resolution output (no upsample-to-input helper needed at crop 256)."""

    def __init__(self, n_classes=2, base=64):
        super().__init__()
        self.inc = _DoubleConv(3, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), _DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), _DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), _DoubleConv(base * 4, base * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), _DoubleConv(base * 8, base * 16))
        self.up1 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.up4 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _DoubleConv(base * 16, base * 8)
        self.dec2 = _DoubleConv(base * 8, base * 4)
        self.dec3 = _DoubleConv(base * 4, base * 2)
        self.dec4 = _DoubleConv(base * 2, base)
        self.outc = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5)
        x = self.dec1(torch.cat([x4, x], dim=1))
        x = self.up2(x)
        x = self.dec2(torch.cat([x3, x], dim=1))
        x = self.up3(x)
        x = self.dec3(torch.cat([x2, x], dim=1))
        x = self.up4(x)
        x = self.dec4(torch.cat([x1, x], dim=1))
        return self.outc(x)


class _TorchvisionSeg(nn.Module):
    """Return model(x)['out'], and optionally load COCO-pretrained weights."""

    def __init__(self, factory, weights):
        super().__init__()
        self.m = factory(weights=weights, num_classes=2, progress=False)

    def forward(self, x):
        return self.m(x)['out']


BASELINES = {
    'unet': lambda: UNet(n_classes=2),
    'fcn_resnet50': lambda: _TorchvisionSeg(tvseg.fcn_resnet50, None),
    'fcn_resnet50_coco': lambda: _TorchvisionSeg(tvseg.fcn_resnet50, 'DEFAULT'),
    'deeplabv3_resnet50': lambda: _TorchvisionSeg(tvseg.deeplabv3_resnet50, None),
    'deeplabv3_resnet50_coco': lambda: _TorchvisionSeg(tvseg.deeplabv3_resnet50, 'DEFAULT'),
}


def build(name):
    if name not in BASELINES:
        raise KeyError('unknown baseline %r; available: %s' % (name, sorted(BASELINES)))
    return BASELINES[name]()
