"""
cloudfill.py -- compare classic / neural gap fillers with LKLG on the SAME test bench as evaluate.py.

For every gap rate this rebuilds exactly the sequences and observations that evaluate() uses
(same test windows, same seeded cloud masks, same noise), then:
    spatiotemporal / dineof / dincae : fill the cloud gaps of those observations
    lklg                             : run the assimilation cycle (cold start) as in evaluate()
and scores all of them with the same metrics.rmse on the same days (after `spin_up`).

Two RMSE numbers are reported:
    rmse        all ocean pixels (identical to evaluate.py)
    rmse_cloud  only pixels hidden by cloud (what a pure gap filler is really asked to recover)
Gap fillers keep the noisy observed values at visible pixels, whereas LKLG denoises them, so the
all-pixel RMSE favours LKLG; rmse_cloud is the like-for-like gap-filling number.

DINEOF and the spatiotemporal fill use only the test observations. DINCAE is trained once on the
TRAIN block (noisy truth + random clouds), never on test days.
"""
import json
import os

import numpy as np
import torch

from ..baselines.dincae import DINCAE, fit as dincae_fit, predict as dincae_predict
from ..baselines.gapfill_classic import dineof, spatiotemporal_fill
from ..da.cycle import make_obs_seq, run_cycle
from ..data.masks import random_cloud_masks
from ..utils import say
from . import metrics as M


def train_dincae(cfg, data, steps, device, base_gap=0.1, seed=0):
    """Train DINCAE on the train block only: noisy truth observed through random daily clouds."""
    a, b = data.range("train")
    truth = data.chl[a:b]                                                   # [T,H,W]
    T, H, W = truth.shape
    g = torch.Generator(device=data.device).manual_seed(5000 + seed)
    m = random_cloud_masks(T, H, W, base_gap, data.ocean, generator=g)[:, 0]
    noisy = truth + cfg.data.obs_noise * torch.randn(truth.shape, device=data.device, generator=g)
    model = DINCAE().to(device)
    say(f"training DINCAE on train days {a}-{b} ({steps} steps)")
    dincae_fit(model, (noisy * m).cpu().numpy(), m.cpu().numpy().astype(bool),
               data.ocean.cpu().numpy(), steps=steps, persist=False, device=device, seed=seed)
    return model


def _fill(name, obs_np, mask_np, ocean_np, dincae_model, dineof_k, device):
    """obs_np, mask_np: [B,L,H,W] numpy (mask True = observed). Returns filled [B,L,H,W]."""
    B, L, H, W = obs_np.shape
    if name == "spatiotemporal":
        return np.stack([spatiotemporal_fill(obs_np[b], mask_np[b]) for b in range(B)])
    if name == "dineof":     # one long series built from all test windows
        f = dineof(obs_np.reshape(B * L, H, W), mask_np.reshape(B * L, H, W), ocean_np, k=dineof_k)
        return f.reshape(B, L, H, W)
    if name == "dincae":
        return np.stack([dincae_predict(dincae_model, obs_np[b], mask_np[b], ocean_np, device=device)[0]
                         for b in range(B)])
    raise ValueError(name)


def compare_cloudfill(cfg, data, model, methods=("spatiotemporal", "dineof", "dincae", "lklg"),
                      gap_rates=None, dineof_k=10, dincae_steps=2000):
    ec = cfg.eval
    gap_rates = ec.gap_rates if gap_rates is None else gap_rates
    dev = data.device
    ocean_np = data.ocean.cpu().numpy().astype(bool)
    st = torch.as_tensor(data.starts("test", ec.seq_len, ec.n_seq), device=dev)
    x, u, st = data.gather(st, ec.seq_len)                                  # truth [B,L,1,H,W]
    B, L = x.shape[:2]
    ts = list(range(ec.spin_up, L))

    dincae_model = train_dincae(cfg, data, dincae_steps, dev) if "dincae" in methods else None
    res = {}
    for gap in gap_rates:
        res[gap] = {}
        g = torch.Generator(device=dev).manual_seed(1000 + int(gap * 100))  # same masks as evaluate()
        obs = make_obs_seq(x, data.ocean, cfg.data.obs_noise, cfg.data.n_max, gap, g)
        obs_np = torch.stack([o.y_grid for o in obs], 1)[:, :, 0].cpu().numpy()      # [B,L,H,W]
        mask_np = torch.stack([o.mask for o in obs], 1)[:, :, 0].cpu().numpy() > 0.5
        hidden = [(1 - o.mask) * data.ocean.view(1, 1, *o.shape) for o in obs]
        for name in methods:
            if name == "lklg":
                model.eval()
                with torch.no_grad():
                    A, _, _ = run_cycle(model, x[:, 0] * 0, u, obs)
            else:
                f = torch.tensor(_fill(name, obs_np, mask_np, ocean_np, dincae_model, dineof_k, dev),
                                 dtype=x.dtype, device=dev)
                A = [f[:, t][:, None] for t in range(L)]
            pa = torch.stack([A[t] for t in ts], 1).flatten(0, 1)
            tr = torch.stack([x[:, t] for t in ts], 1).flatten(0, 1)
            hid = torch.stack([hidden[t] for t in ts], 1).flatten(0, 1)
            cloud = (((pa - tr) ** 2 * hid).sum() / hid.sum().clamp(min=1)).sqrt()
            res[gap][name] = {"rmse": M.rmse(pa, tr, data.ocean), "rmse_cloud": float(cloud),
                              "acc": M.acc(pa, tr, data.ocean)}
            say(f"gap {gap}  {name:15s} {res[gap][name]}")
    return res


def tables(res, methods):
    gaps = list(res)
    out = []
    for key, title in (("rmse", "RMSE, all ocean pixels (same as evaluate.py)"),
                       ("rmse_cloud", "RMSE, cloud-hidden pixels only"),
                       ("acc", "Anomaly correlation")):
        out.append(f"## {title}\n| method | " + " | ".join(f"gap {int(g * 100)}%" for g in gaps) + " |\n|---|"
                   + "---|" * len(gaps))
        for m in methods:
            out.append(f"| {m} | " + " | ".join(f"{res[g][m][key]:.3f}" for g in gaps) + " |")
        out.append("")
    return "\n".join(out)


def save(cfg, res, methods):
    os.makedirs(cfg.run.out_dir, exist_ok=True)
    base = os.path.join(cfg.run.out_dir, f"{cfg.run.name}_cloudfill")
    json.dump({str(k): v for k, v in res.items()}, open(base + ".json", "w"), indent=2)
    md = tables(res, methods)
    open(base + ".md", "w").write(md)
    return md
