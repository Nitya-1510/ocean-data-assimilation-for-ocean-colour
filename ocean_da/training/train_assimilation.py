"""
train_assimilation.py -- STAGES 2 and 3: train the whole cycle (forecast + learned gain + refiner).

Each training step:
  1. sample B windows of L consecutive days from the TRAIN block
  2. start the state from a BAD first guess (zeros, or truth + large noise): the model must learn to
     recover from errors, as it must at test time (cold start)
  3. draw a random cloud gap rate in [gap_min, gap_max] per sample, and a fresh cloud mask every day
  4. run the cycle (forecast, observe, analyse) L times; every output is differentiable
  5. loss = NLL + MSE of analyses + lam_forecast * MSE of backgrounds (+ K regulariser, + physics)
  6. back-propagate THROUGH ALL L cycles ("unrolled" training), clip gradients, step
The best validation checkpoint (lowest analysis RMSE) is saved.
Stage 3 repeats this with longer windows (unroll_finetune) and a smaller learning rate, which teaches
the model to stay stable over more cycles.
"""
import math
import os

import numpy as np
import torch

from ..da.cycle import make_obs_seq, run_cycle
from ..da.losses import assimilation_loss, koopman_reg, mse, physics_penalty
from ..data.observations import split_obs
from ..utils import say


_BEST = {}   # best validation RMSE seen so far, per checkpoint file; shared by stages 2 and 3 in one run


def make_optimizer(model, lr, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 50) * (0.5 * (1 + math.cos(math.pi * min(i / max(steps, 1), 1.0))) * 0.95 + 0.05))
    return opt, sched                        # 50-step warm-up, then cosine decay to 5%


def first_guess(x0, rng_t):
    """A deliberately bad initial state: half zeros (cold start), half truth + strong noise."""
    B = x0.shape[0]
    pick = (torch.rand(B, 1, 1, 1, device=x0.device) < 0.5).float()
    return pick * 0 + (1 - pick) * (x0 + 0.5 * torch.randn_like(x0))


@torch.no_grad()
def validate(model, data, cfg, gap=0.5, n=16, L=None):
    """Analysis RMSE on the validation block with a fixed gap rate and fixed masks (comparable over time).
    Uses the SAME horizon and spin-up as the test bench (cfg.eval.seq_len / spin_up), so the 'best'
    checkpoint is chosen under test-like conditions."""
    L = cfg.eval.seq_len if L is None else L
    skip = cfg.eval.spin_up
    model.eval()
    st = torch.as_tensor(data.starts("val", L, n), device=data.device)
    x, u, _ = data.gather(st, L)
    g = torch.Generator(device=data.device).manual_seed(7)
    obs = make_obs_seq(x, data.ocean, cfg.data.obs_noise, cfg.data.n_max, gap, g)
    A, _, _ = run_cycle(model, x[:, 0] * 0, u, obs)
    o = data.ocean.view(1, 1, *data.ocean.shape)
    se = sum((((a - x[:, t]) ** 2) * o).sum() for t, a in enumerate(A) if t >= skip)
    cnt = o.sum() * x.shape[0] * (L - skip)
    model.train()
    return float((se / cnt).sqrt())


def train_assimilation(model, data, cfg, steps, lr, unroll, tag="assim"):
    tc = cfg.train
    if steps <= 0:
        return []
    opt, sched = make_optimizer(model, lr, steps)
    rng = np.random.default_rng(tc.seed + 1)
    key = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_best.pt")
    best, hist = _BEST.get(key, float("inf")), []      # a later stage must BEAT the earlier stage's best to overwrite it
    os.makedirs(cfg.run.ckpt_dir, exist_ok=True)
    model.train()
    for it in range(1, steps + 1):
        x, u, _ = data.batch("train", tc.batch, unroll, rng)
        B = x.shape[0]
        gaps = tc.gap_min + (tc.gap_max - tc.gap_min) * torch.rand(B, device=data.device)
        obs = make_obs_seq(x, data.ocean, cfg.data.obs_noise, cfg.data.n_max, gaps)
        held = []
        if tc.heldout_frac > 0:                        # hide some observed pixels and score on them as well
            new = []
            for o in obs:
                oi, hm, hv = split_obs(o, tc.heldout_frac)
                new.append(oi)
                held.append((hm, hv))
            obs = new
        A, Bg, LV = run_cycle(model, first_guess(x[:, 0], None), u, obs)
        loss, parts = assimilation_loss(A, Bg, LV, x, data.ocean, tc.lam_forecast)
        for t, (hm, hv) in enumerate(held):            # extra weight on pixels the model never saw
            loss = loss + mse(A[t] * hm, hv * hm, data.ocean) * (hm.mean() + 1e-6) ** 0 / len(held)
        loss = loss + koopman_reg(model, tc.lam_koopman)
        if tc.lam_phys > 0:
            loss = loss + tc.lam_phys * physics_penalty(A, u, data.ocean, tc.u_idx, tc.v_idx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.clip)
        opt.step()
        sched.step()
        hist.append(float(loss))
        if it % tc.log_every == 0:
            say(f"[{tag} {it:5d}/{steps}] loss {np.mean(hist[-tc.log_every:]):.4f}  mse_a {parts['mse_a']:.4f}  mse_b {parts['mse_b']:.4f}")
        if it % tc.val_every == 0 or it == steps:
            v = validate(model, data, cfg)
            say(f"[{tag} {it:5d}/{steps}] val RMSE {v:.4f}" + ("  (best)" if v < best else ""))
            if v < best and math.isfinite(v):
                best = v
                _BEST[key] = best
                torch.save(model.state_dict(), key)
    return hist
