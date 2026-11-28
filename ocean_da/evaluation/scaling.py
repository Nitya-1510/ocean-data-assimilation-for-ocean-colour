"""
scaling.py -- THE headline experiment: how does cost grow with the number of grid points N?

For grids 16x16 ... 64x64 (N = 256 ... 4096) we measure one analysis step of
  explicit-B EnOI : builds the full N x N covariance             -> memory ~ 4 N^2 bytes (analytic column)
  localised EnOI  : only needed columns,  N x n                  -> memory ~ 4 N n
  LKLG gain       : learned gain with rank r', n observations   -> memory ~ n r' (independent of N)
The analytic byte counts are exact formulas; the timings are measured on the machine that runs this
(the weights of LKLG are UNTRAINED here: cost does not depend on training). Use a GPU for realistic times.
"""
import torch

from ..baselines.enoi import EnOI
from ..baselines.linear_kf import LinearEOF
from ..da.cycle import make_obs_seq
from ..data.synthetic import make_synthetic
from ..models.lklg import LKLG
from ..utils import Timer


class _FakeData:
    """Minimal stand-in for OceanData: random fields on an HxW grid."""

    def __init__(self, H, W, C, device, T=300):
        d = make_synthetic(T=T, H=H, W=W, n_drivers=C, obs_noise=0.1, seed=0)
        self.H, self.W, self.C, self.device = H, W, C, device
        self.chl = torch.tensor(d["chl"], device=device)
        self.drivers = torch.tensor(d["drivers"], device=device)
        self.ocean = torch.tensor(d["ocean"], device=device)
        self.split = d["split"].tolist()

    def range(self, split):
        return 0, self.T_end

    @property
    def T_end(self):
        return self.chl.shape[0]


def _time(fn, reps=3):
    ts = []
    for _ in range(reps):
        with Timer() as t:
            fn()
        ts.append(t.ms)
    return min(ts)


@torch.no_grad()
def scaling_study(cfg, device):
    rows = []
    n_obs = cfg.data.n_max
    for g in cfg.eval.scaling_grids:
        H = W = int(g)
        fd = _FakeData(H, W, cfg.data.n_drivers, device)
        N = H * W
        x = fd.chl[:1].unsqueeze(1)
        obs = make_obs_seq(x.unsqueeze(1), fd.ocean, cfg.data.obs_noise, n_obs, 0.5)[0]
        n = int(obs.valid.sum())
        eof = LinearEOF(min(cfg.eval.kf_modes, N // 2)).fit(fd)
        X = fd.chl[: cfg.eval.enoi_members].flatten(1)
        X = (X - X.mean(0)) / (X.shape[0] - 1) ** 0.5
        xb = x * 0
        row = {"grid": f"{H}x{W}", "N": N, "n_obs": n,
               "bytes_explicit_B": 4 * N * N, "bytes_localised": 4 * N * n}
        for tag, expl in (("explicit", True), ("localised", False)):
            e = EnOI(X, eof, cfg.data.obs_noise, H, W, cfg.eval.enoi_radius, expl)
            try:
                row[f"ms_enoi_{tag}"] = _time(lambda: e.analyse(xb, obs))
            except RuntimeError:                                   # out of memory
                row[f"ms_enoi_{tag}"] = float("nan")
        m = LKLG(cfg, H, W, cfg.data.n_drivers, fd.ocean).to(device).eval()
        u = fd.drivers[:1]
        st = m.init_state(xb, u)
        row["ms_lklg_step"] = _time(lambda: m.step(st, u, obs))
        row["bytes_lklg_gain"] = 4 * n * cfg.model.rank_gain
        rows.append(row)
    return rows
