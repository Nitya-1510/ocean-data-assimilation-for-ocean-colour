"""
decoder.py -- turn a latent vector back into a full field (mean + uncertainty).

  latent z -> linear -> small (H/4 x W/4) feature map -> two transposed convolutions up to H x W
           -> fuse with [reference field, drivers] at full resolution
           -> mean increment + log-variance (+ optional bloom correction)

The `ref` field (the previous analysis) is added back: the network predicts a CHANGE relative to
yesterday's field. That skip connection keeps fine detail that a 64-number latent cannot hold, which is
how this design avoids the "autoencoder floor" seen in the earlier experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import softclamp
from .heads import BloomHead, MeanLogvarHeads


class LatentDecoder(nn.Module):
    def __init__(self, C, c1, c2, H, W, r, use_bloom=True):
        super().__init__()
        self.c2, self.h4, self.w4 = c2, H // 4, W // 4
        self.fc = nn.Linear(r, c2 * self.h4 * self.w4)                    # vector -> small feature map
        self.up = nn.Sequential(
            nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1), nn.GELU(),   # H/4 -> H/2
            nn.ConvTranspose2d(c1, c1, 4, stride=2, padding=1), nn.GELU(),   # H/2 -> H
        )
        self.fuse = nn.Sequential(nn.Conv2d(c1 + 1 + C, c1, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(c1, c1, 3, padding=1), nn.GELU())
        self.heads = MeanLogvarHeads(c1)
        self.bloom = BloomHead(C, c1) if use_bloom else None

    def forward(self, z, x_prev, u, ocean):
        """z [B,r]; x_prev [B,1,H,W] reference field; u [B,C,H,W] drivers; ocean [H,W].
        Returns (mean, logvar), both [B,1,H,W], exactly 0 on land."""
        h = F.gelu(self.fc(z)).view(-1, self.c2, self.h4, self.w4)
        h = self.up(h)                                                    # [B,c1,H,W]
        h = self.fuse(torch.cat([h, x_prev, u], dim=1))                   # mix latent detail with the reference field
        inc, logvar = self.heads(h)
        mean = x_prev + inc                                               # predict a change from the reference
        if self.bloom is not None:
            mean = mean + self.bloom(mean, u)                             # optional nonlinear correction
        o = ocean.view(1, 1, *ocean.shape)
        return softclamp(mean) * o, logvar * o                            # bounded; land stays exactly 0
