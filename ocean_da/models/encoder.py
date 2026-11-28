"""
encoder.py -- compress a grid into a short vector.

Two small CNNs share the same trunk:
  StateEncoder   : (current chlorophyll field + drivers)  -> latent z           (size r)
  DriverEncoder  : (drivers only)                          -> forcing vector u   (size r_u)

Two stride-2 convolutions shrink H x W by 4 in each direction, then one linear layer makes the
vector. H and W must therefore be divisible by 4.
"""
import torch
import torch.nn as nn


class _Trunk(nn.Module):
    def __init__(self, cin, c1, c2, H, W, out_dim):
        super().__init__()
        assert H % 4 == 0 and W % 4 == 0, "H and W must be divisible by 4"
        self.conv = nn.Sequential(
            nn.Conv2d(cin, c1, 3, padding=1), nn.GELU(),                 # [B,c1,H,W]
            nn.Conv2d(c1, c1, 3, stride=2, padding=1), nn.GELU(),        # [B,c1,H/2,W/2]
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.GELU(),        # [B,c2,H/4,W/4]
        )
        self.fc = nn.Linear(c2 * (H // 4) * (W // 4), out_dim)           # flatten -> vector

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


class StateEncoder(_Trunk):
    """z = E(x, u): the field and the drivers are stacked as channels and compressed together."""

    def __init__(self, C, c1, c2, H, W, r):
        super().__init__(1 + C, c1, c2, H, W, r)

    def forward(self, x, u):                      # x [B,1,H,W], u [B,C,H,W]
        return super().forward(torch.cat([x, u], dim=1))


class DriverEncoder(_Trunk):
    """u_lat = D(u): turns the day's physical drivers into the forcing vector of the Koopman dynamics."""

    def __init__(self, C, c1, c2, H, W, r_u):
        super().__init__(C, c1, c2, H, W, r_u)

    def forward(self, u):                         # u [B,C,H,W]
        return super().forward(u)
