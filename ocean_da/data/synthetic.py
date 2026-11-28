"""
synthetic.py -- a fake but structured "ocean", so the whole pipeline runs with no download.

What it generates (one long time series, like a real record):
  drivers  [T,C,H,W]  slowly travelling waves with a seasonal cycle   (stand-in for SST, SSH, currents ...)
  chl      [T,H,W]    chlorophyll anomaly = predictable travelling waves
                      + a NONLINEAR "bloom" response to the drivers two days earlier
                      + unpredictable smooth AR(1) noise (so observations are genuinely needed)
  ocean    [H,W]      land/ocean mask (a land corner, so land handling is exercised)
  obs_chl, obs_mask   a "satellite" stand-in: truth + noise seen through time-varying cloud

Real data replaces this with the output of scripts/build_dataset.py, which has the same names and shapes.

WARNING: this data tests the CODE and the method's behaviour. It says nothing about the real ocean.
"""
import numpy as np
import torch

from .masks import random_cloud_masks
from ..utils import blur2d


def _waves(T, H, W, n_modes, rng, speed=0.35):
    """Sum of travelling waves  A * cos(k.x - omega*t + phase), returned as [T,H,W]."""
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    kx = rng.integers(-3, 4, n_modes)                    # integer wavenumbers keep the field periodic
    ky = rng.integers(-3, 4, n_modes)
    k2 = kx ** 2 + ky ** 2 + 1.0
    omega = speed * (0.6 * kx / k2 + 0.2)                # each mode drifts at its own speed (dispersion)
    amp = rng.normal(size=n_modes) / np.sqrt(k2)         # large scales dominate, like real ocean fields
    ph = rng.uniform(0, 2 * np.pi, n_modes)
    t = np.arange(T)[:, None, None]
    out = np.zeros((T, H, W), np.float32)
    for m in range(n_modes):                             # one mode at a time keeps memory small for long records
        arg = 2 * np.pi * (kx[m] * xs / W + ky[m] * ys / H)[None] - omega[m] * t + ph[m]
        out += (amp[m] * np.cos(arg)).astype(np.float32)
    return out


def make_synthetic(T=2500, H=32, W=32, n_drivers=3, obs_noise=0.1, seed=0, split_gap=7):
    """Build the dictionary that is later saved as data/processed/dataset.npz."""
    rng = np.random.default_rng(seed)
    season = 1.0 + 0.5 * np.cos(2 * np.pi * np.arange(T) / 365.0)[:, None, None]    # yearly modulation

    # --- drivers: waves modulated by a seasonal cycle
    drivers = np.stack([_waves(T, H, W, 10, rng) * season for _ in range(n_drivers)], axis=1)

    # --- chlorophyll: predictable waves + nonlinear bloom response + unpredictable persistent noise
    slow = _waves(T, H, W, 12, rng, speed=0.25)
    lag = 2                                              # chlorophyll reacts to the drivers with a 2-day delay
    d0 = np.roll(drivers[:, 0], lag, axis=0)
    d1 = np.roll(drivers[:, min(1, n_drivers - 1)], lag, axis=0)
    bloom = np.log1p(np.exp(2.0 * (d0 + 0.5 * d1) - 0.5))            # softplus: a threshold-like, bloom-like response
    noise = torch.randn(T, 1, H, W, generator=torch.Generator().manual_seed(seed + 1))
    noise = blur2d(noise, 2.0).squeeze(1).numpy()                     # smooth unpredictable component
    ar = np.zeros_like(noise)
    for t in range(1, T):                                             # AR(1): today's noise remembers yesterday's
        ar[t] = 0.9 * ar[t - 1] + 0.3 * noise[t]
    chl = slow + 0.8 * bloom + ar
    chl = (chl - chl.mean()) / chl.std()                              # unit variance, like real normalised anomalies

    # --- land mask (a corner) and zeroing, so land handling is exercised
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ocean = ((xs + ys) > (0.18 * (H + W))).astype(np.float32)
    chl *= ocean
    drivers = drivers / drivers.std() * ocean

    # --- stand-in satellite: truth + noise seen through time-varying cloud (mean gap about 60%)
    g = torch.Generator().manual_seed(seed + 2)
    gaps = 0.6 + 0.25 * torch.sin(2 * torch.pi * torch.arange(T) / 120.0)    # cloudier / clearer spells
    masks = torch.cat([random_cloud_masks(1, H, W, float(gaps[t]), torch.tensor(ocean), generator=g)
                       for t in range(T)]).squeeze(1).numpy()
    obs_chl = (chl + obs_noise * rng.normal(size=chl.shape)).astype(np.float32) * masks

    # --- time-based split with a gap (no leakage across blocks): 60% train, 15% val, 25% test
    a, b = int(0.60 * T), int(0.75 * T)
    split = np.array([0, a - split_gap, a, b - split_gap, b, T], dtype=np.int64)
    return dict(chl=chl.astype(np.float32), drivers=drivers.astype(np.float32), ocean=ocean,
                obs_chl=obs_chl, obs_mask=masks.astype(np.float32), split=split)
