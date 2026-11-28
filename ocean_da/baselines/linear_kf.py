"""
linear_kf.py -- a reduced-order LINEAR KALMAN FILTER in EOF space. The classical reference.

Why reduced order? A full Kalman filter on N grid points needs an N x N covariance (the cost this
project attacks). The classic cheap version keeps only k leading EOFs (principal patterns), so the
covariance is k x k. This baseline therefore shows the standard way to dodge the cost -- at the price of
discarding everything outside the k patterns (the "truncation" error).

Pieces
  LinearEOF  : fitted on the training period: the EOF basis E [N,k], a one-day linear forecast
               a(t+1) = A a(t) + G f(t) + c  (f = driver features), and its error covariance Q.
  LinearKF   : the filter. Forecast:  a_b = A a + G f + c ;  P_b = A P A^T + Q.
               Analysis (information form, so each sample can have a different number of observations):
                   P_a^-1 = P_b^-1 + E^T M E / R ;   a_a = a_b + P_a E^T M (y - E a_b) / R
               with M = diag(observation mask). Only k x k matrices are inverted.
  res_var    : per-pixel variance the k modes cannot represent; added to the reported uncertainty.
"""
import torch

from ..models.lklg import StepOut


class LinearEOF:
    def __init__(self, k=32, k_u=16):
        self.k, self.k_u = k, k_u

    @torch.no_grad()
    def fit(self, data, split="train"):
        a, b = data.range(split)
        H, W = data.H, data.W
        o = data.ocean.flatten().bool()
        X = data.chl[a:b].flatten(1)[:, o]                                  # [T,No] ocean pixels only
        self.mean = X.mean(0)
        _, S, Vh = torch.linalg.svd(X - self.mean, full_matrices=False)
        E = torch.zeros(H * W, self.k, device=X.device)
        E[o] = Vh[: self.k].T                                               # orthonormal EOFs, 0 on land
        self.E, self.o = E, o
        # driver features: top k_u EOFs of the stacked drivers
        D = data.drivers[a:b].flatten(2)[:, :, o].flatten(1)                # [T, C*No]
        self.dmean = D.mean(0)
        _, _, Vd = torch.linalg.svd(D - self.dmean, full_matrices=False)
        self.Ed = Vd[: self.k_u].T                                          # [C*No,k_u]
        self.o_idx = o
        A_all = (X - self.mean) @ Vh[: self.k].T                            # EOF coefficients [T,k]
        F_all = (D - self.dmean) @ self.Ed
        Z = torch.cat([A_all[:-1], F_all[:-1], torch.ones(len(A_all) - 1, 1, device=X.device)], 1)
        sol = torch.linalg.lstsq(Z, A_all[1:]).solution                     # [k+k_u+1,k]
        self.A, self.G, self.c = sol[: self.k].T, sol[self.k: self.k + self.k_u].T, sol[-1]
        res = A_all[1:] - Z @ sol
        self.Q = res.T @ res / len(res) + 1e-4 * torch.eye(self.k, device=X.device)
        full = (X - self.mean) - A_all @ Vh[: self.k]
        rv = torch.zeros(H * W, device=X.device)
        rv[o] = full.var(0)
        self.res_var = rv.view(1, 1, H, W)                                  # truncation variance per pixel
        return self

    def features(self, u):
        """Driver features f from drivers u [B,C,H,W]."""
        d = u.flatten(2)[:, :, self.o].flatten(1)
        return (d - self.dmean) @ self.Ed

    def project(self, x):                                                   # field -> EOF coefficients
        return (x.flatten(1)[:, self.o] - self.mean) @ self.E[self.o]

    def reconstruct(self, a, H, W):                                         # EOF coefficients -> field
        f = torch.zeros(a.shape[0], H * W, device=a.device)
        f[:, self.o] = a @ self.E[self.o].T + self.mean
        return f.view(-1, 1, H, W)

    def forecast_coef(self, a, u):
        return a @ self.A.T + self.features(u) @ self.G.T + self.c


class LinearKF:
    name = "linear_kf"

    def __init__(self, eof: LinearEOF, noise_std: float, H: int, W: int):
        self.eof, self.R, self.H, self.W = eof, noise_std ** 2, H, W

    def init_state(self, x0, u0):
        a = self.eof.project(x0)
        P = self.eof.Q.expand(a.shape[0], -1, -1).clone() * 10      # start fairly uncertain
        return a, P

    def step(self, state, u_t, obs):
        e = self.eof
        a, P = state
        a_b = e.forecast_coef(a, u_t)
        P_b = e.A @ P @ e.A.T + e.Q
        x_b = e.reconstruct(a_b, self.H, self.W)
        if obs is None:
            a_a, P_a = a_b, P_b
        else:
            E = e.E                                                  # [N,k]
            m = obs.mask.flatten(1)                                  # [B,N]
            HtH = torch.einsum("bn,nk,nl->bkl", m, E, E) / self.R    # E^T M E / R
            Pinv = torch.linalg.inv(P_b)
            P_a = torch.linalg.inv(Pinv + HtH)
            innov = (obs.y_grid.flatten(1) - x_b.flatten(1)) * m     # (y - E a_b) at observed pixels
            rhs = torch.einsum("bn,nk->bk", innov, E) / self.R
            a_a = a_b + torch.einsum("bkl,bl->bk", P_a, rhs)
        x_a = e.reconstruct(a_a, self.H, self.W)
        var = torch.einsum("nk,bkl,nl->bn", e.E, P_a, e.E).view(-1, 1, self.H, self.W) + e.res_var
        lv = torch.log(var.clamp(min=1e-6))
        return StepOut(x_a, x_b, lv), (a_a, P_a)
