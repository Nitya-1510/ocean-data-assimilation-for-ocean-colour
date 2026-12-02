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


def _expm_step(K, B, z, u_lat, dt):
    """z(t+dt) = Phi z + Gamma u from ONE matrix exponential. B=None or u_lat=None: no forcing term."""
    r = K.shape[0]
    if B is None or u_lat is None:
        return z @ torch.matrix_exp(K * dt).T
    r_u = B.shape[1]
    top = torch.cat([K * dt, B * dt], dim=1)                                     # [r, r+r_u]
    bottom = torch.zeros(r_u, r + r_u, device=z.device, dtype=z.dtype)           # zero rows: forcing is constant
    E = torch.matrix_exp(torch.cat([top, bottom], dim=0))                        # [n,n]  exact solution
    return z @ E[:r, :r].T + u_lat @ E[:r, r:].T


class KoopmanDynamics(nn.Module):
    def __init__(self, r: int, r_u: int, eps: float = 0.01, use_forcing: bool = True):
        super().__init__()
        self.r, self.r_u, self.eps = r, r_u, eps
        self.S = nn.Parameter(0.05 * torch.randn(r, r))        # skew part  -> oscillations
        self.L = nn.Parameter(0.05 * torch.randn(r, r))        # decay part  -> damping
        # how the drivers push the latent (absent in the 'no forcing' ablation)
        self.B = nn.Parameter(0.05 * torch.randn(r, r_u)) if use_forcing else None

    def K(self) -> torch.Tensor:
        """The stable r x r dynamics matrix."""
        return self.S - self.S.T - self.L @ self.L.T - self.eps * torch.eye(self.r, device=self.S.device)

    def propagate(self, z: torch.Tensor, u_lat=None, dt: float = 1.0) -> torch.Tensor:
        """z [B,r], u_lat [B,r_u] -> the latent after dt days (dt may be any lead time)."""
        return _expm_step(self.K(), self.B, z, u_lat, dt)

    @torch.no_grad()
    def eigenvalues(self) -> torch.Tensor:
        """Eigenvalues of K. Real part = decay rate per day (negative); imaginary part = oscillation
        frequency (radians per day). Use them to interpret learned timescales."""
        return torch.linalg.eigvals(self.K())


# ======================================================================================================
#  Ablation variants of the latent dynamics (ablation 2: "are stable, exactly solved linear dynamics needed?")
#  Same interface as KoopmanDynamics: propagate(z, u_lat, dt) and eigenvalues().
# ======================================================================================================
class UnstableKoopman(nn.Module):
    """Linear latent dynamics with an UNCONSTRAINED matrix K: nothing stops eigenvalues with a positive real
    part, so the latent may grow without bound over long forecasts."""

    def __init__(self, r: int, r_u: int, use_forcing: bool = True):
        super().__init__()
        self.r, self.r_u = r, r_u
        self.A = nn.Parameter(0.05 * torch.randn(r, r))
        self.B = nn.Parameter(0.05 * torch.randn(r, r_u)) if use_forcing else None

    def K(self) -> torch.Tensor:
        return self.A

    def propagate(self, z, u_lat=None, dt: float = 1.0):
        return _expm_step(self.A, self.B, z, u_lat, dt)

    @torch.no_grad()
    def eigenvalues(self):
        return torch.linalg.eigvals(self.A)


class MLPDynamics(nn.Module):
    """Generic learned update: z' = z + MLP([z, u_lat]). No linear structure, no stability guarantee."""

    def __init__(self, r: int, r_u: int, hidden: int = 128, use_forcing: bool = True):
        super().__init__()
        self.r, self.r_u, self.use_forcing = r, r_u, use_forcing
        self.net = nn.Sequential(nn.Linear(r + (r_u if use_forcing else 0), hidden), nn.GELU(), nn.Linear(hidden, r))
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def propagate(self, z, u_lat=None, dt: float = 1.0):
        inp = torch.cat([z, u_lat], dim=1) if (self.use_forcing and u_lat is not None) else z
        return z + self.net(inp)

    @torch.no_grad()
    def eigenvalues(self):                       # no fixed linear operator, so no eigenvalues
        return torch.full((1,), float("nan"), dtype=torch.complex64)


class GRUDynamics(nn.Module):
    """Gated recurrent update: z' = GRUCell(u_lat, z). The drivers are the input, the latent is the hidden state."""

    def __init__(self, r: int, r_u: int, use_forcing: bool = True):
        super().__init__()
        self.r, self.r_u, self.use_forcing = r, r_u, use_forcing
        self.cell = nn.GRUCell(r_u if use_forcing else 1, r)

    def propagate(self, z, u_lat=None, dt: float = 1.0):
        if self.use_forcing and u_lat is not None:
            inp = u_lat
        else:
            inp = torch.zeros(z.shape[0], 1, device=z.device, dtype=z.dtype)
        return self.cell(inp, z)

    @torch.no_grad()
    def eigenvalues(self):
        return torch.full((1,), float("nan"), dtype=torch.complex64)


DYNAMICS_TYPES = ("koopman", "unstable", "mlp", "gru")


def build_dynamics(m):
    """Pick the latent dynamics by model-config field `dynamics`."""
    if m.dynamics == "koopman":
        return KoopmanDynamics(m.r, m.r_u, m.stable_eps, m.use_forcing)
    if m.dynamics == "unstable":
        return UnstableKoopman(m.r, m.r_u, m.use_forcing)
    if m.dynamics == "mlp":
        return MLPDynamics(m.r, m.r_u, m.dyn_hidden, m.use_forcing)
    if m.dynamics == "gru":
        return GRUDynamics(m.r, m.r_u, m.use_forcing)
    raise KeyError(f"unknown dynamics '{m.dynamics}', choose from {DYNAMICS_TYPES}")
