"""
losses.py -- training objectives. All are averaged over OCEAN pixels only (land has no data).

  gaussian_nll     : trains the mean AND the predicted uncertainty together. Predicting a big variance
                     where the error is big is rewarded, so the log-variance becomes a calibrated 1-sigma.
  assimilation_loss: the analysis should match the truth (NLL + a plain squared error that keeps the mean
                     sharp), and the background (the forecast before seeing data) should too (weight
                     lam_forecast) -- this keeps the forecast model honest and not reliant on the gain.
  koopman_reg      : small penalty on the size of K (stops needlessly large, stiff dynamics).
  physics_penalty  : OPTIONAL advection-diffusion consistency, d x/dt + u.grad x = kappa lap x, using
                     two driver channels as the velocity. Off by default (lam_phys = 0).
"""
import torch
import torch.nn.functional as F


def _ocean_mean(t, ocean):
    o = ocean.view(1, 1, *ocean.shape)
    return (t * o).sum() / (o.sum() * t.shape[0] + 1e-8)


def gaussian_nll(mean, logvar, target, ocean):
    return _ocean_mean(0.5 * (logvar + (target - mean) ** 2 * torch.exp(-logvar)), ocean)


def mse(a, b, ocean):
    return _ocean_mean((a - b) ** 2, ocean)


def assimilation_loss(analyses, backgrounds, logvars, x_true, ocean, lam_forecast=0.5):
    """x_true [B,L,1,H,W]; lists of L tensors. Returns (total, dict of parts for logging)."""
    L = len(analyses)
    nll = ls = lb = 0.0
    for t in range(L):
        tgt = x_true[:, t]
        lv = logvars[t]
        if lv is not None:
            nll = nll + gaussian_nll(analyses[t], lv, tgt, ocean)
        ls = ls + mse(analyses[t], tgt, ocean)
        lb = lb + mse(backgrounds[t], tgt, ocean)
    nll, ls, lb = nll / L, ls / L, lb / L
    total = nll + ls + lam_forecast * lb
    return total, {"nll": float(nll), "mse_a": float(ls), "mse_b": float(lb)}


def koopman_reg(model, lam):
    if lam <= 0 or not hasattr(model, "koopman") or not hasattr(model.koopman, "K"):
        return 0.0
    return lam * (model.koopman.K() ** 2).mean()


def physics_penalty(analyses, u, ocean, u_idx=0, v_idx=1, kappa=0.05):
    """Mean squared residual of d x/dt + u dx/dx + v dx/dy - kappa lap(x) using central differences.
    analyses: list of L tensors [B,1,H,W]; u: [B,L,C,H,W]."""
    if len(analyses) < 2:
        return 0.0
    tot = 0.0
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=u.device).view(1, 1, 3, 3)
    for t in range(1, len(analyses)):
        x = analyses[t]
        dxdt = x - analyses[t - 1]
        gx = (torch.roll(x, -1, 3) - torch.roll(x, 1, 3)) * 0.5
        gy = (torch.roll(x, -1, 2) - torch.roll(x, 1, 2)) * 0.5
        lap = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k)
        uu, vv = u[:, t, u_idx:u_idx + 1], u[:, t, v_idx:v_idx + 1]
        tot = tot + _ocean_mean((dxdt + uu * gx + vv * gy - kappa * lap) ** 2, ocean)
    return tot / (len(analyses) - 1)
