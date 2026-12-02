"""
evaluate.py -- the common test bench. Every method runs on IDENTICAL test sequences, IDENTICAL cloud
masks and IDENTICAL noise (a seeded generator per gap rate), starting cold from zero. The first
`spin_up` cycles are ignored so the filters can settle.

OSSE mode : observe the truth + noise; score against the truth (fully known, scored everywhere).
OSE mode  : use the real satellite mask/values; hide 20% of the observed pixels from every method and
            score on exactly those (the only honest score on real data).
"""
import torch

from ..baselines.enoi import EnOI, EnOILKLG, build_ensemble
from ..baselines.linear_kf import LinearEOF, LinearKF
from ..baselines.persistence import Climatology, Persistence
from ..da.cycle import make_obs_seq, run_cycle
from ..data.observations import split_obs
from . import metrics as M
from .calibration import calibration_report


def build_methods(cfg, data, model=None, explicit_B=False):
    """name -> method object, following the shared interface."""
    ec, noise = cfg.eval, cfg.data.obs_noise
    out = {}
    eof = None
    for n in ec.baselines:
        if n == "climatology":
            out[n] = Climatology(data.ocean)
        elif n == "persistence":
            out[n] = Persistence()
        elif n in ("linear_kf", "enoi", "enoi_lklg"):
            if eof is None:
                eof = LinearEOF(ec.kf_modes).fit(data)
            if n == "linear_kf":
                out[n] = LinearKF(eof, noise, data.H, data.W)
            else:
                X = build_ensemble(data, ec.enoi_members)
                if n == "enoi":
                    out[n] = EnOI(X, eof, noise, data.H, data.W, ec.enoi_radius, explicit_B)
                elif model is not None:
                    out[n] = EnOILKLG(model, X, eof, noise, data.H, data.W, ec.enoi_radius, explicit_B)
    if model is not None:
        out["lklg"] = model
    return out


@torch.no_grad()
def evaluate(cfg, data, methods, gap_rates=None, mode=None):
    ec = cfg.eval
    gap_rates = ec.gap_rates if gap_rates is None else gap_rates
    mode = ec.mode if mode is None else mode
    st = torch.as_tensor(data.starts("test", ec.seq_len, ec.n_seq), device=data.device)
    x, u, st = data.gather(st, ec.seq_len)
    res, calib = {}, {}
    for gap in gap_rates:
        res[gap] = {}
        obs_all = None
        for name, m in methods.items():
            if hasattr(m, "eval"):
                m.eval()
            g = torch.Generator(device=data.device).manual_seed(1000 + int(gap * 100))   # same masks for everyone
            if mode == "ose":
                ti = st[:, None] + torch.arange(ec.seq_len, device=data.device)[None]
                xo, mk = data.obs_chl[ti].unsqueeze(2), data.obs_mask[ti].unsqueeze(2)
                full = make_obs_seq(xo, data.ocean, 0.0, cfg.data.n_max, 0.0, g, masks=mk)
                obs, held = [], []
                for o in full:
                    oi, hm, hv = split_obs(o, 0.2, g)
                    obs.append(oi)
                    held.append((hm, hv))
            else:
                obs = make_obs_seq(x, data.ocean, cfg.data.obs_noise, cfg.data.n_max, gap, g)
            A, Bg, LV = run_cycle(m, x[:, 0] * 0, u, obs)
            ts = range(ec.spin_up, ec.seq_len)
            if mode == "ose":
                num = sum(((A[t] - held[t][1]) ** 2 * held[t][0]).sum() for t in ts)
                den = sum(held[t][0].sum() for t in ts)
                res[gap][name] = {"rmse": float((num / den.clamp(min=1)).sqrt())}
                continue
            pa = torch.stack([A[t] for t in ts], 1).flatten(0, 1)
            pb = torch.stack([Bg[t] for t in ts], 1).flatten(0, 1)
            tr = torch.stack([x[:, t] for t in ts], 1).flatten(0, 1)
            lv = None if LV[0] is None else torch.stack([LV[t] for t in ts], 1).flatten(0, 1)
            res[gap][name] = {"rmse": M.rmse(pa, tr, data.ocean), "rmse_bg": M.rmse(pb, tr, data.ocean),
                              "bias": M.bias(pa, tr, data.ocean), "acc": M.acc(pa, tr, data.ocean),
                              "coverage": M.coverage(pa, lv, tr, data.ocean),
                              "coverage2": M.coverage(pa, lv, tr, data.ocean, k=2.0),
                              **M.detection(pa, tr, data.ocean, ec.bloom_thr)}
            if lv is not None and gap == gap_rates[len(gap_rates) // 2]:
                calib[name] = calibration_report(pa, lv, tr, data.ocean)
    return {"scores": res, "calibration": calib}
