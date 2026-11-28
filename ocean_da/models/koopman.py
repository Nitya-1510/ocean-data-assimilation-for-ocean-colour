"""
koopman.py -- linear latent dynamics, solved exactly.

The latent vector z evolves as

        dz/dt = K z + B u(t)          (u = driver forcing, held constant over one day)

The exact solution over a step dt comes from ONE matrix exponential of an augmented matrix:

        [ Phi  Gamma ]            [ K*dt  B*dt ]
        [  0     I   ]  = expm(   [  0     0   ] )          =>   z(t+dt) = Phi z(t) + Gamma u

So forecasting any lead time costs a matrix-vector product (r x r, tiny), never a time-stepping loop.
`dt` can be any real number, which is what "any lead time in one shot" means.

Stability by construction:   K = S - S^T - L L^T - eps * I
  * S - S^T is skew-symmetric: pure rotation, i.e. oscillations (seasonal cycle, propagating patterns)
  * -L L^T  is negative semi-definite: pure decay (bloom decay)
  * -eps I  adds a minimum damping
so the real part of every eigenvalue of K is <= -eps. The latent can never blow up.
"""
import torch
import torch.nn as nn


class KoopmanDynamics(nn.Module):
    def __init__(self, r: int, r_u: int, eps: float = 0.01):
        super().__init__()
        self.r, self.r_u, self.eps = r, r_u, eps
        self.S = nn.Parameter(0.05 * torch.randn(r, r))        # skew part  -> oscillations
        self.L = nn.Parameter(0.05 * torch.randn(r, r))        # decay part  -> damping
        self.B = nn.Parameter(0.05 * torch.randn(r, r_u))      # how the drivers push the latent

    def K(self) -> torch.Tensor:
        """The stable r x r dynamics matrix."""
        return self.S - self.S.T - self.L @ self.L.T - self.eps * torch.eye(self.r, device=self.S.device)

    def propagate(self, z: torch.Tensor, u_lat: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        """z [B,r], u_lat [B,r_u] -> the latent after dt days (dt may be any lead time)."""
        n = self.r + self.r_u
        top = torch.cat([self.K() * dt, self.B * dt], dim=1)                     # [r, r+r_u]
        bottom = torch.zeros(self.r_u, n, device=z.device, dtype=z.dtype)        # zero rows: forcing is constant
        E = torch.matrix_exp(torch.cat([top, bottom], dim=0))                    # [n,n]  exact solution
        Phi, Gam = E[: self.r, : self.r], E[: self.r, self.r:]                   # blocks of the exponential
        return z @ Phi.T + u_lat @ Gam.T                                         # row-vector form of Phi z + Gamma u

    @torch.no_grad()
    def eigenvalues(self) -> torch.Tensor:
        """Eigenvalues of K. Real part = decay rate per day (negative); imaginary part = oscillation
        frequency (radians per day). Use them to interpret learned timescales."""
        return torch.linalg.eigvals(self.K())
