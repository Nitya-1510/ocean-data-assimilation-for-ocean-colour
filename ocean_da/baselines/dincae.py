"""DINCAE-style cloud removal (Barth et al. 2020): a small U-Net that sees a window of
2*half+1 consecutive days (values + observed-mask per day) and predicts the centre-day
field and its log-variance.

Training trick (as in DINCAE): extra clouds are dropped from the INPUT at random, and the
Gaussian NLL is computed on the pixels that were observed in the original data, including
those hidden from the input. The network therefore learns to fill real gaps.

    model = DINCAE(half=2).to(device)
    fit(model, data, mask, ocean, steps=3000)
    filled, logvar = predict(model, data, mask, ocean)

data/mask: (T, H, W) numpy, mask True = observed.  Values should be normalised (e.g. log10
chlorophyll, zero mean / unit std from the TRAIN period only).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GELU())


class DINCAE(nn.Module):
    def __init__(self, half=2, width=32):
        super().__init__()
        self.half = half
        cin = 2 * (2 * half + 1) + 1          # values + masks per day + ocean mask
        self.e1, self.e2, self.e3 = _block(cin, width), _block(width, 2 * width), _block(2 * width, 4 * width)
        self.d2, self.d1 = _block(6 * width, 2 * width), _block(3 * width, width)
        self.out = nn.Conv2d(width, 2, 1)     # mean, log-variance

    def forward(self, x):
        H, W = x.shape[-2:]
        p = (-H) % 4, (-W) % 4                # pad so two 2x poolings divide evenly
        x = F.pad(x, (0, p[1], 0, p[0]), mode="replicate")
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        b = self.d2(torch.cat([b, F.interpolate(c, scale_factor=2)], 1))
        a = self.d1(torch.cat([a, F.interpolate(b, scale_factor=2)], 1))
        o = self.out(a)[..., :H, :W]
        return o[:, :1], o[:, 1:].clamp(-8, 4)


def _window(vals, msk, ocean, t, half, extra=None):
    """vals/msk: (T,H,W) tensors -> (C,H,W) input for centre day t (edges repeat).
    `extra` (H,W) optionally hides more pixels on EVERY day of the window."""
    T = vals.shape[0]
    ids = [min(max(t + k, 0), T - 1) for k in range(-half, half + 1)]
    m = msk[ids]
    if extra is not None:
        m = m * (extra if extra.dim() == 3 else extra[None])
    v = vals[ids] * m
    return torch.cat([v, m, ocean[None]], 0)


def fit(model, data, mask, ocean, steps=3000, batch=16, lr=1e-3, drop=(0.2, 0.8),
        blob=9, w_visible=0.1, persist=True, device=None, seed=0, log=200):
    """Extra clouds are hidden from the input during training; the loss is weighted towards
    pixels that were observed in the data but hidden from the input.
    persist=True : the SAME blobs hide all days of the window (clouds that last several days).
    persist=False: an independent cloud pattern every day (what ocean_da.data.masks produces)."""
    device = device or next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    vals = torch.tensor(np.nan_to_num(data), dtype=torch.float32, device=device)
    msk = torch.tensor(mask, dtype=torch.float32, device=device)
    oc = torch.tensor(ocean, dtype=torch.float32, device=device)
    T, H, W = vals.shape
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for s in range(steps):
        ts = torch.randint(0, T, (batch,), generator=g).tolist()
        X, Y, M, E = [], [], [], []
        for t in ts:
            rate = drop[0] + (drop[1] - drop[0]) * torch.rand(1, generator=g).item()
            w_days = 2 * model.half + 1
            nd = 1 if persist else w_days
            n = torch.randn(nd, 1, H, W, generator=g).to(device)
            n = F.avg_pool2d(n, blob, 1, blob // 2, count_include_pad=False)
            thr = torch.quantile(n.flatten(1), rate, dim=1).view(nd, 1, 1)
            extra_win = (n[:, 0] > thr).float()                       # [nd,H,W], 1 = stays visible
            if persist:
                extra_win = extra_win.expand(w_days, H, W)
            extra = extra_win[model.half]                             # centre day (used for the loss)
            X.append(_window(vals, msk, oc, t, model.half, extra_win))
            Y.append(vals[t]); M.append(msk[t]); E.append(extra)
        X = torch.stack(X)
        Y, M, E = torch.stack(Y)[:, None], torch.stack(M)[:, None], torch.stack(E)[:, None]
        mu, lv = model(X)
        nll = 0.5 * (lv + (Y - mu) ** 2 * torch.exp(-lv))
        w = (M * (1 - E) + w_visible * M * E) * oc
        loss = (nll * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if log and s % log == 0:
            print(f"[dincae] step {s:5d}  loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, data, mask, ocean, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    vals = torch.tensor(np.nan_to_num(data), dtype=torch.float32, device=device)
    msk = torch.tensor(mask, dtype=torch.float32, device=device)
    oc = torch.tensor(ocean, dtype=torch.float32, device=device)
    mus, lvs = [], []
    for t in range(vals.shape[0]):
        mu, lv = model(_window(vals, msk, oc, t, model.half)[None])
        mus.append(mu[0, 0]); lvs.append(lv[0, 0])
    mu, lv = torch.stack(mus).cpu().numpy(), torch.stack(lvs).cpu().numpy()
    filled = np.where(mask, data, mu)         # keep real observations untouched
    return filled, lv
