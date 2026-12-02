"""
fit_kalman.py -- estimate the two ingredients of the classical latent Kalman gain (ablation 'kalman').

  D : linear observation operator, field ~ D z      (ridge regression of the true fields on their encoded latents)
  P : latent forecast-error covariance              (statistics of  z_b - z_true  over training days)

Call it after the model's encoder / decoder / Koopman part have been trained (and again after each training
phase that changes them), so D and P describe the current model.
"""
import numpy as np
import torch

from ..utils import say


@torch.no_grad()
def fit_kalman_gain(model, data, cfg, n_batches=40, L=4, ridge=1e-3):
    gain = model.gain
    if gain is None or not hasattr(gain, "set_statistics"):
        return
    was = model.training
    model.eval()
    tc = cfg.train
    rng = np.random.default_rng(tc.seed + 11)
    Z, X, E = [], [], []
    for _ in range(n_batches):
        x, u, _ = data.batch("train", tc.batch, L + 1, rng)                  # x [B,L+1,1,H,W]
        for t in range(1, L + 1):
            z_prev = model.encoder(x[:, t - 1], u[:, t - 1])
            z_true = model.encoder(x[:, t], u[:, t])
            z_b = model.koopman.propagate(z_prev, model.latent_forcing(u[:, t]))
            Z.append(z_true)
            X.append(x[:, t].flatten(1))
            E.append(z_b - z_true)
    Z, X, E = torch.cat(Z), torch.cat(X), torch.cat(E)
    r = Z.shape[1]
    G = Z.T @ Z
    D = torch.linalg.solve(G + ridge * G.diagonal().mean() * torch.eye(r, device=Z.device), Z.T @ X).T   # [N,r]
    P = (E.T @ E) / E.shape[0] + 1e-4 * torch.eye(r, device=Z.device)
    gain.set_statistics(D, P)
    say(f"fitted Kalman gain statistics from {Z.shape[0]} latent samples")
    model.train(was)
