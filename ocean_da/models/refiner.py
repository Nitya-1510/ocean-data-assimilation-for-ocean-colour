"""
refiner.py -- finishes the analysis in the FULL field, so the result is not limited by the latent size.

The problem it solves: the learned gain changes the latent z (r numbers). A decoder can only draw what
those r numbers can express (the "latent floor" seen in the earlier autoencoder experiments), so
pixel-level details of the observations would be lost. The refiner looks at the observation grid
directly and adds a small correction on top of the decoded analysis:

   inputs : decoded analysis, observation mask, residual (obs - analysis) at the observed pixels,
            plus that residual smoothed at two scales and the local observation density
   output : a correction dx and a correction to the log-variance
   cost   : O(N): a few dilated convolutions, no covariance matrix anywhere

Dilated convolutions (dilation 1, 2, 4, 8) give a receptive field of about 31 pixels with few
parameters, so an observation can influence its neighbourhood. The last layer starts at zero, so the
refiner begins as "do nothing" and only learns corrections that help.
"""
import torch
import torch.nn as nn

from ..utils import blur2d, softclamp


class Refiner(nn.Module):
    def __init__(self, c: int = 24, sigmas=(2.0, 5.0)):
        super().__init__()
        self.sigmas = sigmas
        cin = 3 + 2 * len(sigmas)       # [analysis, mask, residual] + (smoothed residual, density) per scale
        self.net = nn.Sequential(
            nn.Conv2d(cin, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=4, dilation=4), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=8, dilation=8), nn.GELU(),
            nn.Conv2d(c, 2, 1),                                  # 2 outputs: dx and d(logvar)
        )
        nn.init.zeros_(self.net[-1].weight)                      # start as "do nothing"
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_a, lv_a, obs, ocean):
        m = obs.mask
        resid = (obs.y_grid - x_a) * m                           # what the data still disagree about
        ch = [x_a, m, resid]
        for s in self.sigmas:
            den = blur2d(m, s)                                   # how densely observed each neighbourhood is
            ch.append(blur2d(resid, s) / (den + 1e-2))           # normalised smoothing = "average disagreement nearby"
            ch.append(den)
        out = self.net(torch.cat(ch, dim=1))
        o = ocean.view(1, 1, *ocean.shape)
        return softclamp(x_a + out[:, :1]) * o, (lv_a + out[:, 1:]).clamp(-6.0, 3.0) * o
