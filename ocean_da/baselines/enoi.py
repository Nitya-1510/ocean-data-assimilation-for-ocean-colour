"""
enoi.py -- Ensemble Optimal Interpolation (EnOI) with distance localisation.

EnOI replaces the evolving covariance of the Kalman filter by a STATIC covariance built from an ensemble
of historical fields (anomalies X, [n_members, N]):  B = X^T X / (n-1).
Raw B has long-range spurious correlations (few members), so it is multiplied element-wise by a
Gaussian taper  exp(-d^2 / 2 r^2)  (localisation). The analysis is the usual Kalman update:

    x_a = x_b + B H^T (H B H^T + R)^-1 (y - H x_b)

Two ways to compute the SAME answer (tests/test_enoi.py checks they agree):
  explicit_B = False : only the needed columns B H^T [N,n] and H B H^T [n,n] are formed.   O(N n) memory
  explicit_B = True  : the full N x N matrix B is built first.                              O(N^2) memory
The explicit version is the "classical high-dimensional covariance" whose cost scaling.py measures.

Classes
  EnOI      : background from the linear EOF forecast (LinearEOF) -- a fair classical reference.
  EnOILKLG  : background from the NEURAL Koopman forecast, analysis by EnOI. Isolates how much of
              LKLG's accuracy comes from its forecast and how much from its learned gain.
"""
import torch

from ..models.lklg import StepOut


def build_ensemble(data, n_members, split="train"):
    """Evenly spaced training fields minus their mean -> anomalies [n,N] scaled by 1/sqrt(n-1)."""
    a, b = data.range(split)
    days = torch.linspace(a, b - 1, n_members, device=data.device).long()
    X = data.chl[days].flatten(1)
    X = X - X.mean(0, keepdim=True)
    return X / (max(n_members - 1, 1) ** 0.5)


def _pix_coords(H, W, device):
    r, c = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    return torch.stack([r.flatten(), c.flatten()], -1).float()                  # [N,2] in pixels


class EnOI:
    name = "enoi"

    def __init__(self, X, eof, noise_std, H, W, radius=4.0, explicit_B=False):
        self.X, self.eof, self.R = X, eof, noise_std ** 2
        self.H, self.W, self.radius, self.explicit = H, W, radius, explicit_B
        self.pix = _pix_coords(H, W, X.device)
        self.var_b = (X ** 2).sum(0)                                            # diag of B  [N]

    # ----- forecast (overridden by EnOILKLG) -------------------------------------------------
    def init_state(self, x0, u0):
        return x0

    def forecast(self, state, u_t):
        a = self.eof.project(state)
        return self.eof.reconstruct(self.eof.forecast_coef(a, u_t), self.H, self.W)

    def wrap(self, x_a, u_t):
        return x_a

    # ----- analysis ---------------------------------------------------------------------------
    def analyse(self, x_b, obs):
        B_, n = obs.idx.shape
        valid = obs.valid.float()
        xo = self.X[:, obs.idx]                                                 # [m,B,n] ensemble at observed pixels
        po = self.pix[obs.idx]                                                  # [B,n,2]
        if self.explicit:
            Bfull = (self.X.T @ self.X) * self._taper(self.pix, self.pix)       # [N,N]  <- the heavy matrix
            C = Bfull[:, obs.idx].permute(1, 0, 2)                              # [B,N,n]
            Soo = torch.stack([Bfull[obs.idx[b]][:, obs.idx[b]] for b in range(B_)])
        else:
            Xt = self.X                                                         # [m,N]
            C = torch.einsum("mn,mbk->bnk", Xt, xo) * self._taper(self.pix, po)   # [B,N,n] localised cov
            Soo = torch.einsum("mbi,mbj->bij", xo, xo) * self._taper(po, po, batched=True)
        eye = torch.eye(n, device=x_b.device).expand(B_, -1, -1)
        vmask = valid[:, :, None] * valid[:, None, :]
        S = Soo * vmask + self.R * eye * valid[:, :, None] + eye * (1 - valid)[:, :, None]   # padded rows -> identity
        fb = x_b.flatten(1).gather(1, obs.idx)
        d = (obs.values - fb) * valid                                           # innovation
        sol = torch.linalg.solve(S, d.unsqueeze(-1))                            # [B,n,1]
        x_a = x_b.flatten(1) + (C * valid[:, None, :]).bmm(sol).squeeze(-1)
        Sinv_Ct = torch.linalg.solve(S, (C * valid[:, None, :]).transpose(1, 2))   # [B,n,N]
        red = (C * valid[:, None, :] * Sinv_Ct.transpose(1, 2)).sum(-1)
        var_a = (self.var_b.unsqueeze(0) - red).clamp(min=1e-6)
        x_a = x_a.view(-1, 1, self.H, self.W) * self.eof_ocean(x_b)
        return x_a, torch.log(var_a).view(-1, 1, self.H, self.W) * self.eof_ocean(x_b)

    def eof_ocean(self, x):
        return self.eof.o.view(1, 1, self.H, self.W).float()

    def _taper(self, p, q, batched=False):
        if batched:
            d2 = ((p[:, :, None, :] - q[:, None, :, :]) ** 2).sum(-1)           # [B,n,n]
        elif q.dim() == 3:
            d2 = ((p[None, :, None, :] - q[:, None, :, :]) ** 2).sum(-1)        # [B,N,n]
        else:
            d2 = ((p[:, None, :] - q[None, :, :]) ** 2).sum(-1)                 # [N,N]
        return torch.exp(-d2 / (2 * self.radius ** 2))

    def step(self, state, u_t, obs):
        x_b = self.forecast(state, u_t)
        if obs is None:
            x_a, lv = x_b, None
        else:
            x_a, lv = self.analyse(x_b, obs)
        return StepOut(x_a, x_b, lv), self.wrap(x_a, u_t)


class EnOILKLG(EnOI):
    """EnOI analysis on top of the neural model's forecast. The model's own state is re-encoded
    from the EnOI analysis so the next forecast continues from it."""
    name = "enoi_lklg"

    def __init__(self, model, *a, **k):
        super().__init__(*a, **k)
        self.model = model

    def init_state(self, x0, u0):
        return self.model.init_state(x0, u0)

    def forecast(self, state, u_t):
        self._state = state
        return self.model.forecast_step(state, u_t)[1]

    def wrap(self, x_a, u_t):
        return self.model.reencode(x_a, u_t)
