"""
masks.py -- cloud masks: which pixels the satellite can see on a given day.

Real ocean-colour images have blob-shaped gaps (clouds), not scattered single pixels. We imitate that:
draw white noise, blur it so it forms blobs, then keep the brightest (1 - gap_rate) fraction of pixels
as "observed".

    mask == 1  -> pixel observed
    mask == 0  -> pixel hidden (cloud) or land
"""
import torch

from ..utils import blur2d


def random_cloud_masks(B: int, H: int, W: int, gap_rates, ocean: torch.Tensor,
                       sigma: float = 2.5, generator=None) -> torch.Tensor:
    """Return [B,1,H,W] float masks.

    gap_rates : float or tensor [B]; the fraction of ALL pixels that is hidden.
    ocean     : [H,W] (1 ocean, 0 land); land is never observed.
    sigma     : blur width in pixels; larger = bigger cloud blobs.
    generator : optional torch.Generator, so every method can be given the identical masks.
    """
    dev = ocean.device
    noise = torch.randn(B, 1, H, W, device=dev, generator=generator)      # white noise
    noise = blur2d(noise, sigma)                                           # blobs instead of salt-and-pepper
    gap = torch.as_tensor(gap_rates, dtype=torch.float32, device=dev).expand(B)
    k = (gap * H * W).long().clamp(0, H * W - 1)                           # how many pixels to hide
    srt = noise.flatten(1).sort(dim=1).values                              # sorted noise per sample [B,H*W]
    thr = srt.gather(1, k[:, None])                                        # threshold = the k-th smallest value
    mask = (noise > thr.view(B, 1, 1, 1)).float()                          # observed where noise is above threshold
    return mask * ocean.view(1, 1, H, W)                                   # land is never observed
