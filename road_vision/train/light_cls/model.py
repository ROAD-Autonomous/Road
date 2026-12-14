"""HYBRID2 / V15 all-weather light-state CNN: 3 x 32 x 16 crop -> 4 logits (red, yellow, green, off).
Compact ~135k-param 4-conv CNN (<0.35 ms on 1-thread laptop CPU) with 4x2 spatial pooling preserving top/mid/bot lamp position."""
import torch
from torch import nn


class LightNet(nn.Module):
    def __init__(self, n_cls=4):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True))
        self.f = nn.Sequential(
            blk(3, 24),
            nn.MaxPool2d(2),
            blk(24, 48),
            nn.MaxPool2d(2),
            blk(48, 96),
            blk(96, 96),
            nn.AdaptiveAvgPool2d((4, 2)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(96 * 8, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, n_cls),
        )

    def forward(self, x):
        return self.head(self.f(x))
