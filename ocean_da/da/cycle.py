"""
cycle.py -- run a method through a sequence of assimilation cycles.

One CYCLE = forecast the state one day ahead, then correct it with that day's observations.
Running many cycles back to back ("cycling") is what real operational DA does, and it is what the
model is trained on: errors from today's analysis feed tomorrow's forecast, so the model must learn
to stay stable over time, not just to fix one isolated field.

Every method (neural or baseline) follows the same interface:
    state = method.init_state(x0, u0)
    out, state = method.step(state, u_t, obs_t)     # out.analysis, out.background, out.logvar
"""
import torch

from ..data.masks import random_cloud_masks
from ..data.observations import build_obs


def make_obs_seq(x, ocean, noise_std, n_max, gap_rates, generator=None, sigma=2.5, masks=None):
    """Build one ObsBatch per day from a truth sequence x [B,L,1,H,W] (OSSE: observe the truth + noise).

    gap_rates : float or tensor [B]; fraction of pixels hidden by cloud (same for every day of a sample)
    masks     : optional [B,L,1,H,W] real satellite masks (OSE mode); overrides the random cloud masks
    A fresh cloud pattern is drawn every day, like real clouds that move.
    """
    B, L, _, H, W = x.shape
    seq = []
    for t in range(L):
        if masks is None:
            m = random_cloud_masks(B, H, W, gap_rates, ocean, sigma, generator)
        else:
            m = masks[:, t]
        seq.append(build_obs(x[:, t], m, ocean, noise_std, n_max, generator))
    return seq


def run_cycle(method, x0, u, obs_seq):
    """Run `method` over L days.
    x0 : [B,1,H,W] first-guess field used to start the state (zeros = a cold start)
    u  : [B,L,C,H,W] drivers; obs_seq: list of L ObsBatch (an entry may be None = no data that day)
    Returns lists (analyses, backgrounds, logvars) of per-day tensors [B,1,H,W]."""
    state = method.init_state(x0, u[:, 0])
    A, Bg, LV = [], [], []
    for t in range(u.shape[1]):
        out, state = method.step(state, u[:, t], obs_seq[t])
        A.append(out.analysis)
        Bg.append(out.background)
        LV.append(out.logvar)
    return A, Bg, LV
