"""HYBRID2 light-state CNN: 3 x 32 x 16 crop -> 4 logits (red, yellow, green, off). About 25k parameters."""
import torch
from torch import nn


class LightNet(nn.Module):
    def __init__(self, n_cls=4):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.f = nn.Sequential(blk(3, 16), nn.MaxPool2d(2), blk(16, 32), nn.MaxPool2d(2), blk(32, 64),
                               nn.AdaptiveAvgPool2d((4, 2)))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 8, n_cls))

    def forward(self, x):
        return self.head(self.f(x))
