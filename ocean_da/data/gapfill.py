"""
gapfill.py -- classical cloud removal (gap filling) of satellite fields, in torch.

A real ocean-colour "cloud-free" product is usually made by filling the cloudy pixels with an algorithm. These two
imitate that, so we can ask how the DA model behaves when its observations are a gap-filled product, not raw clear-sky pixels.

    Y     [B,L,1,H,W]  observed values (anything where cloudy)
    M     [B,L,1,H,W]  1 where the sensor saw the pixel (cloud-free ocean), 0 elsewhere
    ocean [H,W]        1 ocean / 0 land
Both return a complete field [B,L,1,H,W]: observed pixels are kept exactly as they are, land is 0.

  fill_spatial : each day alone. Gaussian-weighted average of the visible neighbours (normalised convolution). Widens the
                 blur only where a cloud is too big for the first scale. Cannot invent structure under big clouds.
  fill_eof     : DINEOF-style. Uses the whole window of days: iteratively fits a low-rank (k EOF) model and replaces the cloudy
                 pixels by its reconstruction. Uses days both before AND after (a real product does too).
"""
import torch

from ..utils import blur2d


def fill_spatial(Y, M, ocean, sigmas=(2.0, 4.0, 8.0), min_weight=0.05):
    B, L, _, H, W = Y.shape
    y, m = Y.flatten(0, 1), M.flatten(0, 1) * ocean.view(1, 1, H, W)
    est = torch.zeros_like(y)
    known = torch.zeros_like(y, dtype=torch.bool)
    for s in sigmas:
        den = blur2d(m, s)
        e = blur2d(y * m, s) / den.clamp(min=1e-6)
        ok = (den >= min_weight) & ~known
        est = torch.where(ok, e, est)
        known = known | ok
    out = torch.where(m > 0, y, est) * ocean.view(1, 1, H, W)          # pixels never reached stay 0 (the anomaly mean)
    return out.view(B, L, 1, H, W)


def fill_eof(Y, M, ocean, k=6, iters=40):
    B, L, _, H, W = Y.shape
    init = fill_spatial(Y, M, ocean)
    out = init.clone()
    sel = ocean.flatten() > 0
    for b in range(B):
        obs = (M[b, :, 0] * ocean).flatten(1)[:, sel] > 0                # [L,P] observed
        yb = Y[b, :, 0].flatten(1)[:, sel]
        X = init[b, :, 0].flatten(1)[:, sel].clone()
        if (~obs).any():
            kk = min(k, min(X.shape))
            for _ in range(iters):
                U, S, Vh = torch.linalg.svd(X, full_matrices=False)
                R = (U[:, :kk] * S[:kk]) @ Vh[:kk]
                X = torch.where(obs, yb, R)
        full = torch.zeros(L, H * W, device=Y.device, dtype=Y.dtype)
        full[:, sel] = X
        out[b, :, 0] = full.view(L, H, W)
    return out * ocean.view(1, 1, 1, H, W)
