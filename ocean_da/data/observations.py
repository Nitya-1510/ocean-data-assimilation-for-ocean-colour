"""
observations.py -- the Obs object (contract 1 of the project).

Every method (the neural model AND every baseline) receives the SAME observations, built once by
build_obs(). One ObsBatch holds two views of the same measurements:

  list view : values / coords / valid / idx   -> used by the attention-based gain network
              (handles any number and layout of points, no image needed)
  grid view : mask / y_grid                   -> used by the refiner and the grid-based baselines

Because the number of visible pixels differs from day to day, the list view is padded to a fixed
length n_max, and `valid` marks the real entries. Padded entries carry zeros and must be ignored.
"""
from dataclasses import dataclass

import torch


@dataclass
class ObsBatch:
    values: torch.Tensor   # [B,n]     noisy observed values (0 where padded)
    coords: torch.Tensor   # [B,n,2]   (row, col) scaled to [0,1] (0 where padded)
    valid: torch.Tensor    # [B,n]     bool, True for real observations
    idx: torch.Tensor      # [B,n]     flat pixel index (row*W + col) of each observation
    mask: torch.Tensor     # [B,1,H,W] 1 where an observation is used
    y_grid: torch.Tensor   # [B,1,H,W] the observed values scattered on the grid (0 elsewhere)
    shape: tuple           # (H, W)

    def n_obs(self) -> torch.Tensor:
        """Number of real observations per sample [B]."""
        return self.valid.sum(1)


def _scatter_views(idx, vals, valid, H, W):
    """Rebuild the grid views (mask, y_grid) from the list view.
    scatter_ writes vals[b, j] into position idx[b, j] of a flat H*W vector."""
    B = idx.shape[0]
    mask = torch.zeros(B, H * W, device=idx.device).scatter_(1, idx, valid.float())
    yg = torch.zeros(B, H * W, device=idx.device).scatter_(1, idx, vals * valid.float())
    return mask.view(B, 1, H, W), yg.view(B, 1, H, W)


def build_obs(field: torch.Tensor, mask: torch.Tensor, ocean: torch.Tensor, noise_std: float,
              n_max: int, generator=None) -> ObsBatch:
    """Sample noisy observations of `field` at the pixels where `mask` == 1.

    field : [B,1,H,W] the true (or satellite) values
    mask  : [B,1,H,W] 1 where the sensor can see
    If more than n_max pixels are observable, a random subset of n_max is kept, and ALL methods then
    see exactly that subset (the grid view is rebuilt from it), so comparisons stay fair.
    """
    B, _, H, W = field.shape
    flat_f = field.flatten(1)                                              # [B,N]
    flat_m = (mask * ocean.view(1, 1, H, W)).flatten(1)                    # observable pixels [B,N]
    # Score trick: observable pixels get a random number in (1,2], the others 0. top-k then returns a
    # random subset of the observable pixels (and zeros, flagged invalid, if there are fewer than n).
    score = flat_m * (1.0 + torch.rand(flat_m.shape, device=field.device, generator=generator))
    n = min(n_max, H * W)
    top = score.topk(n, dim=1)
    idx, valid = top.indices, top.values > 0
    noise = noise_std * torch.randn(idx.shape, device=field.device, generator=generator)
    vals = (flat_f.gather(1, idx) + noise) * valid.float()                 # truth + noise, 0 on padding
    row = (idx // W).float() / max(H - 1, 1)                               # row in [0,1]
    col = (idx % W).float() / max(W - 1, 1)                                # col in [0,1]
    coords = torch.stack([row, col], dim=-1) * valid.unsqueeze(-1).float()
    m, yg = _scatter_views(idx, vals, valid, H, W)
    return ObsBatch(vals, coords, valid, idx, m, yg, (H, W))


def split_obs(obs: ObsBatch, frac: float, generator=None):
    """Hide a random fraction of the observations from the model (held-out observations).

    Returns (obs_input, held_mask, held_vals):
      obs_input  the observations the model is allowed to see
      held_mask  [B,1,H,W] marks the withheld pixels
      held_vals  [B,1,H,W] the withheld values on the grid (what the model is scored on)
    Training or testing on withheld pixels measures prediction where the model did NOT look, which is
    exactly the real-data (OSE) situation."""
    H, W = obs.shape
    held = obs.valid & (torch.rand(obs.valid.shape, device=obs.valid.device, generator=generator) < frac)
    keep = obs.valid & ~held
    vals = obs.values * keep.float()
    m, yg = _scatter_views(obs.idx, vals, keep, H, W)
    coords = obs.coords * keep.unsqueeze(-1).float()
    inp = ObsBatch(vals, coords, keep, obs.idx, m, yg, obs.shape)
    held_mask, held_vals = _scatter_views(obs.idx, obs.values, held, H, W)
    return inp, held_mask, held_vals
