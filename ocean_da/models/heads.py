"""
heads.py -- the output heads that sit on top of the decoder features.

MeanLogvarHeads : a mean increment and a log-variance (the uncertainty) per pixel.
BloomHead       : a small NONLINEAR correction computed from the predicted field and the drivers.
                  The Koopman dynamics are linear, so this is where sharp, threshold-like blooms can still
                  be represented. Its last layer starts at zero, so training begins as "pure linear
                  dynamics" and the head only switches on if it helps.
"""
import torch
import torch.nn as nn


class MeanLogvarHeads(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mean = nn.Conv2d(c, 1, 1)           # 1x1 conv: per-pixel linear read-out of the features
        self.logvar = nn.Conv2d(c, 1, 1)

    def forward(self, h):
        # log-variance is clamped so the loss cannot explode early in training
        return self.mean(h), self.logvar(h).clamp(-6.0, 3.0)


class BloomHead(nn.Module):
    def __init__(self, C, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1 + C, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, 1, 1))
        nn.init.zeros_(self.net[-1].weight)       # start switched off
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mean, u):
        return self.net(torch.cat([mean, u], dim=1))
