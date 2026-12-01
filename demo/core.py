"""
core.py -- the bridge between the trained model and the web page.

One function matters: run_scenario(). It picks a window of TEST days (days the model never trained on),
hides a chosen fraction of pixels behind "clouds", runs LKLG and the baselines through the same
forecast -> observe -> correct cycle used in evaluation, and returns plain numbers (lists) for the page to draw.
The page never touches PyTorch; it only receives JSON.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)                                   # configs and checkpoints use paths relative to the project root

from config import load_config                                    # noqa: E402
from run import load_best, stage_data                             # noqa: E402
from ocean_da.da.cycle import make_obs_seq, run_cycle             # noqa: E402
from ocean_da.data.dataset import OceanData                       # noqa: E402
from ocean_da.data.masks import random_cloud_masks                # noqa: E402
from ocean_da.evaluation.evaluate import build_methods            # noqa: E402
from ocean_da.utils import get_device, seed_all                   # noqa: E402

SHOW = ("persistence", "linear_kf", "enoi", "lklg")      # methods drawn in the page
NICE = {"lklg": "LKLG (ours)", "linear_kf": "Linear Kalman filter", "enoi": "EnOI",
        "persistence": "Persistence", "climatology": "Climatology", "enoi_lklg": "EnOI + LKLG"}


class Engine:
    def __init__(self, config="configs/lklg_medium.yaml", sets=None):
        self.cfg = load_config(config, list(sets or []))
        seed_all(self.cfg.run.seed)
        self.dev = get_device("cpu")                       # CPU is plenty for a 32x32 demo and avoids GPU surprises
        stage_data(self.cfg)                               # builds the synthetic dataset if it is missing
        self.data = OceanData(self.cfg.data.path, self.dev)
        self.model = load_best(self.cfg, self.data, self.dev).eval()
        self.methods = build_methods(self.cfg, self.data, self.model)
        self.test_range = self.data.range("test")
        self.L = self.cfg.eval.seq_len

    def info(self):
        a, b = self.test_range
        return {"H": self.data.H, "W": self.data.W, "days": self.L, "spin_up": self.cfg.eval.spin_up,
                "test_first": int(a), "test_last": int(b - self.L),
                "methods": [{"id": k, "name": NICE.get(k, k)} for k in self.methods if k in SHOW],
                "ocean": self.data.ocean.cpu().numpy().astype(int).tolist()}

    @torch.no_grad()
    def run_scenario(self, start_day, gap, seed=0):
        a, b = self.test_range
        start_day = int(min(max(start_day, a), b - self.L))
        st = torch.as_tensor([start_day], device=self.dev)
        x, u, _ = self.data.gather(st, self.L)             # truth [1,L,1,H,W], drivers [1,L,C,H,W]
        H, W = self.data.H, self.data.W
        g = torch.Generator(device=self.dev).manual_seed(int(seed))
        masks = torch.stack([random_cloud_masks(1, H, W, float(gap), self.data.ocean, 2.5, g)
                             for _ in range(self.L)], 1)   # fresh cloud pattern every day
        obs = make_obs_seq(x, self.data.ocean, self.cfg.data.obs_noise, self.cfg.data.n_max, 0.0, g, masks=masks)
        ocean = self.data.ocean
        rnd = lambda t: np.round(t.squeeze().cpu().numpy(), 2).tolist()      # noqa: E731
        out = {"start_day": start_day, "gap": float(gap),
               "truth": [rnd(x[:, t]) for t in range(self.L)],
               "sat": [rnd(obs[t].y_grid) for t in range(self.L)],
               "mask": [rnd(obs[t].mask) for t in range(self.L)],
               "methods": {}}
        n_ocean = float(ocean.sum())
        for name, m in self.methods.items():
            if name not in SHOW:
                continue
            A, Bg, LV = run_cycle(m, x[:, 0] * 0, u, obs)     # cold start from zeros, like the evaluation
            rm = [float((((A[t] - x[:, t]) ** 2) * ocean).sum() / n_ocean) ** 0.5 for t in range(self.L)]
            d = {"analysis": [rnd(A[t]) for t in range(self.L)], "rmse": [round(v, 4) for v in rm]}
            if LV[0] is not None:
                d["std"] = [rnd(torch.exp(0.5 * LV[t])) for t in range(self.L)]
            out["methods"][name] = d
        return out
