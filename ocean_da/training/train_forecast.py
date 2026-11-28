"""
train_forecast.py -- STAGE 1: teach the model to forecast, with no observations at all.

Why first? The assimilation stage assumes a decent background. If the forecast is garbage, the gain
network would spend all its capacity patching the forecast instead of learning to use data.
The model starts from the true field on day 0, then forecasts L days ahead with obs=None. The loss
compares each forecast with the truth (Gaussian NLL + squared error) and also trains the
autoencoder path (encoder -> decoder) because the first step re-encodes the true field.
"""
import numpy as np
import torch

from ..da.losses import gaussian_nll, koopman_reg, mse
from ..utils import say
from .train_assimilation import make_optimizer


def train_forecast(model, data, cfg, steps=None):
    tc = cfg.train
    steps = tc.steps_forecast if steps is None else steps
    if steps <= 0:
        return []
    opt, sched = make_optimizer(model, tc.lr, steps)
    rng = np.random.default_rng(tc.seed)
    hist = []
    model.train()
    for it in range(1, steps + 1):
        x, u, _ = data.batch("train", tc.batch, tc.unroll + 1, rng)     # x [B,L,1,H,W]
        state = model.init_state(x[:, 0], u[:, 0])
        loss = 0.0
        for t in range(1, x.shape[1]):
            out, state = model.step(state, u[:, t], None)                # obs=None: pure forecast
            loss = loss + mse(out.background, x[:, t], data.ocean)
            if out.logvar is not None:
                loss = loss + gaussian_nll(out.background, out.logvar, x[:, t], data.ocean)
        loss = loss / (x.shape[1] - 1) + koopman_reg(model, tc.lam_koopman)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.clip)
        opt.step()
        sched.step()
        hist.append(float(loss))
        if it % tc.log_every == 0 or it == steps:
            say(f"[forecast {it:5d}/{steps}] loss {np.mean(hist[-tc.log_every:]):.4f}")
    return hist
