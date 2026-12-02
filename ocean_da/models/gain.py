"""
gain.py -- the LEARNED GAIN: the part that replaces the Kalman gain and the covariance matrix.

  Kalman :  K = B H^T (H B H^T + R)^-1       needs B, an N x N matrix (N = number of grid points)
  Here   :  delta_z = U(z_b) . ( V^T d )      two small learned factors; no N x N or N x n matrix exists

Steps inside forward():
  1. Each observation becomes a TOKEN made of: Fourier features of its (row, col), its value, and its
     innovation d (observation minus what the forecast said at that pixel).
  2. A null token is added, so there is always at least one valid token (no NaN on a day with no data).
  3. A few learned MEMORY tokens read the observation tokens by cross-attention, then talk to each other
     by self-attention. They are a learned summary of "what the data say, and where".
  4. V (one rank-r' vector per observation) is predicted from each token and the memory summary.
     s = V^T d collapses all n innovations into just r' numbers.
  5. U (an r x r' matrix that depends on the forecast latent z_b and the memory summary) maps s to a
     latent correction delta_z.
Cost grows with the number of observations n (times r'), NOT with the number of grid points N.

Two properties are unit-tested (tests/test_gain.py): the output does not depend on the ORDER of the
observations, and it does not depend on how much PADDING is appended.
"""
import math

import torch
import torch.nn as nn

from .quantum_layer import QuantumMixer


class FourierFeatures(nn.Module):
    """Encode coordinates in [0,1] as sin / cos at several frequencies, so the network can resolve both
    large-scale and fine-scale position differences."""

    def __init__(self, n_freq: int):
        super().__init__()
        self.register_buffer("freqs", math.pi * (2.0 ** torch.arange(n_freq)))   # pi, 2pi, 4pi, ...
        self.dim = 2 * 2 * n_freq                                                # (row,col) x (sin,cos) x n_freq

    def forward(self, c):                                   # c [B,n,2]
        a = c.unsqueeze(-1) * self.freqs                    # [B,n,2,F]
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1).flatten(-2)       # [B,n,dim]


class GainNetwork(nn.Module):
    def __init__(self, r, d=64, mem=16, rank=32, n_freq=6, heads=4,
                 use_quantum=False, n_qubits=6, q_layers=2, use_memory=True):
        super().__init__()
        self.r, self.rank = r, rank
        self.use_memory = use_memory       # ablation: False = no memory tokens; pool the observation tokens directly
        self.ff = FourierFeatures(n_freq)
        self.tok = nn.Sequential(nn.Linear(self.ff.dim + 2, d), nn.GELU(), nn.Linear(d, d))   # +2 = value, innovation
        self.null = nn.Parameter(torch.zeros(1, 1, d))             # always-valid token
        if use_memory:                                             # (not built when ablated, so parameter counts stay honest)
            self.memory = nn.Parameter(0.1 * torch.randn(1, mem, d))   # learned memory tokens
            self.cross = nn.MultiheadAttention(d, heads, batch_first=True)   # memory reads the observations
            self.selfa = nn.MultiheadAttention(d, heads, batch_first=True)   # memory tokens talk to each other
            self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.v_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, rank))        # per-observation V
        self.u_head = nn.Sequential(nn.Linear(r + d, d), nn.GELU(), nn.Linear(d, r * rank))    # U from (z_b, summary)
        nn.init.normal_(self.u_head[-1].weight, std=0.01)          # start with a small correction
        nn.init.zeros_(self.u_head[-1].bias)
        self.quantum = QuantumMixer(d, n_qubits, q_layers) if use_quantum else None

    def forward(self, z_b, obs, innov):
        """z_b [B,r] forecast latent; obs: ObsBatch; innov [B,n] = observation - forecast (0 where invalid).
        Returns delta_z [B,r], the latent correction."""
        B, n = innov.shape
        valid = obs.valid
        # 1. tokens: [Fourier(coords), value, innovation] -> MLP -> d numbers per observation
        feat = torch.cat([self.ff(obs.coords), obs.values.unsqueeze(-1), innov.unsqueeze(-1)], dim=-1)
        t = self.tok(feat) * valid.unsqueeze(-1)                                   # [B,n,d]; padded tokens are zeroed
        # 2. prepend the always-valid null token so attention never sees an all-masked row
        toks = torch.cat([self.null.expand(B, 1, -1), t], dim=1)
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=t.device), valid], dim=1)
        # 3. memory tokens: cross-attention (read the data), self-attention (mix), MLP; each with residual + norm
        if self.use_memory:
            m = self.memory.expand(B, -1, -1)
            m = self.n1(m + self.cross(m, toks, toks, key_padding_mask=~keep, need_weights=False)[0])
            m = self.n2(m + self.selfa(m, m, m, need_weights=False)[0])
            m = self.n3(m + self.mlp(m))
            pooled = m.mean(1)                                                     # [B,d] memory summary
        else:                                                                      # ablation: no memory, plain masked mean of the tokens
            kf = keep.unsqueeze(-1).float()
            pooled = (toks * kf).sum(1) / kf.sum(1)
        if self.quantum is not None:
            pooled = pooled + self.quantum(pooled)                                 # optional quantum mixing (residual)
        # 4. V: per-observation rank-r' vectors; s = V^T d  (sum over observations)
        V = self.v_head(torch.cat([t, pooled.unsqueeze(1).expand(-1, n, -1)], dim=-1))   # [B,n,rank]
        V = V * valid.unsqueeze(-1)                                                # padding contributes nothing
        cnt = valid.sum(1).clamp(min=1).float().sqrt().unsqueeze(-1)               # sqrt(n) keeps scale steady
        s = (V * innov.unsqueeze(-1)).sum(1) / cnt                                 # [B,rank]
        # 5. U: depends on the forecast latent and the memory summary
        U = self.u_head(torch.cat([z_b, pooled], dim=-1)).view(B, self.r, self.rank)
        return torch.bmm(U, s.unsqueeze(-1)).squeeze(-1)                           # delta_z = U s   [B,r]


# ======================================================================================================
#  Ablation variants of the gain (ablation 1: "is the learned attention gain really needed?").
#  Every variant has the same call signature as GainNetwork:  forward(z_b, obs, innov) -> delta_z [B,r]
# ======================================================================================================
class IdentityGain(nn.Module):
    """'Simple correction' baseline: delta_z = W . sum_i phi(x_i) d_i / sqrt(n)   (a fixed Fourier basis of the
    pixel position, one learned linear map W). No attention, no memory, does not look at the forecast z_b."""

    def __init__(self, r, n_freq=6):
        super().__init__()
        self.ff = FourierFeatures(n_freq)
        self.proj = nn.Linear(self.ff.dim, r, bias=False)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, z_b, obs, innov):
        v = obs.valid.float()
        cnt = v.sum(1).clamp(min=1).sqrt().unsqueeze(-1)
        s = (self.ff(obs.coords) * (innov * v).unsqueeze(-1)).sum(1) / cnt        # [B,dim]
        return self.proj(s)


class DenseGain(nn.Module):
    """'Full learned linear map' baseline: delta_z = K . d_grid, with K a dense r x N matrix and d_grid the
    innovation scattered on the grid. No low rank, no attention. Parameters and memory grow with N."""

    def __init__(self, r, N):
        super().__init__()
        self.N = N
        self.lin = nn.Linear(N, r, bias=False)
        nn.init.normal_(self.lin.weight, std=0.01)

    def forward(self, z_b, obs, innov):
        v = obs.valid.float()
        grid = torch.zeros(innov.shape[0], self.N, device=innov.device, dtype=innov.dtype)
        grid.scatter_add_(1, obs.idx, innov * v)
        cnt = v.sum(1).clamp(min=1).sqrt().unsqueeze(-1)
        return self.lin(grid / cnt)


class KalmanGain(nn.Module):
    """Classical reduced-order Kalman gain in the SAME latent space (no learned parameters).
        delta_z = (P^-1 + Hz^T R^-1 Hz)^-1 Hz^T R^-1 d          (algebraically equal to P Hz^T (Hz P Hz^T + R)^-1 d)
    Hz = rows of a linear observation operator D (N x r, fitted by ridge regression of the field on the latent);
    P = r x r latent forecast-error covariance estimated from the training data; R = obs_std^2 I.
    Both are set by training/fit_kalman.py. Until then the gain returns 0 (analysis = background)."""

    def __init__(self, r, N, obs_std):
        super().__init__()
        self.obs_std = obs_std
        self.register_buffer("D", torch.zeros(N, r))
        self.register_buffer("Pinv", torch.eye(r))
        self.register_buffer("fitted", torch.zeros(()))

    def set_statistics(self, D, P):
        self.D.copy_(D)
        self.Pinv.copy_(torch.linalg.inv(P))
        self.fitted.fill_(1.0)

    def forward(self, z_b, obs, innov):
        if float(self.fitted) == 0.0:
            return torch.zeros_like(z_b)
        v = obs.valid.float().unsqueeze(-1)
        Hz = self.D[obs.idx] * v                                                  # [B,n,r]
        s2 = self.obs_std ** 2
        A = self.Pinv.unsqueeze(0) + torch.einsum("bnr,bns->brs", Hz, Hz) / s2
        rhs = torch.einsum("bnr,bn->br", Hz, innov) / s2
        return torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)


GAIN_TYPES = ("attention", "none", "identity", "dense", "kalman")


def build_gain(cfg, H, W):
    """Pick the gain by cfg.model.gain_type (use_gain=False is the same as 'none'). Returns None for 'none'."""
    m = cfg.model
    kind = "none" if not m.use_gain else m.gain_type
    if kind not in GAIN_TYPES:
        raise KeyError(f"unknown gain_type '{kind}', choose from {GAIN_TYPES}")
    if kind == "none":
        return None
    if kind == "attention":
        return GainNetwork(m.r, m.d_tok, m.mem_tokens, m.rank_gain, m.n_freq, m.heads,
                           m.use_quantum, m.n_qubits, m.q_layers, m.use_memory)
    if kind == "identity":
        return IdentityGain(m.r, m.n_freq)
    if kind == "dense":
        return DenseGain(m.r, H * W)
    return KalmanGain(m.r, H * W, cfg.data.obs_noise)
