"""
run_gapfilled_experiment.py -- EXPERIMENT 2: what does the model do when the satellite data is already cloud-removed?

No retraining: it loads the model you already trained (checkpoints/<run.name>_best.pt) and runs the SAME test sequences, truth and
cloud masks (the evaluation stage's seeds) with four kinds of observations:

  cloudy            raw clear-sky pixels only (this reproduces the normal evaluation of LKLG)
  filled_spatial    the cloudy field gap-filled day by day (Gaussian-weighted neighbours); every ocean pixel is then observed
  filled_eof        the cloudy field gap-filled with a low-rank EOF fit over the window (DINEOF-style); every ocean pixel observed
  clean             no clouds at all: truth + noise at every ocean pixel (the best case)

The filled values are treated as ordinary observations (the model is not told which pixels were filled). That is the point of the
experiment: filled pixels carry errors that are smooth and structured, not the white noise the gain was trained on.

For reference it also scores the gap-filled products on their own (no model): how good is the cloud removal itself?

Usage (from the project folder):
  python scripts/run_gapfilled_experiment.py --config configs/real.yaml
  python scripts/run_gapfilled_experiment.py --config configs/real.yaml --n_max 512     # same number of pixels as normal training

Outputs: results/experiment_gapfilled.json, .csv and .md
"""
import argparse
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config  # noqa: E402
from ocean_da.da.cycle import make_obs_seq, run_cycle  # noqa: E402
from ocean_da.data.dataset import OceanData  # noqa: E402
from ocean_da.data.gapfill import fill_eof, fill_spatial  # noqa: E402
from ocean_da.data.observations import build_obs  # noqa: E402
from ocean_da.evaluation import metrics as M  # noqa: E402
from ocean_da.models.registry import build_model  # noqa: E402
from ocean_da.utils import get_device, say  # noqa: E402

MODES = ["cloudy", "filled_spatial", "filled_eof", "clean"]
LABEL = {"cloudy": "Cloudy (raw clear-sky pixels)", "filled_spatial": "Gap-filled: spatial", "filled_eof": "Gap-filled: EOF (DINEOF-style)",
         "clean": "Cloud-free (best case)"}
METRICS = ["rmse", "bias", "acc", "coverage", "coverage2"]


def load_model(cfg, data, dev):
    model = build_model("lklg", cfg, data).to(dev)
    for tag in ("best", "last"):
        p = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_{tag}.pt")
        if os.path.exists(p):
            model.load_state_dict(torch.load(p, map_location=dev))
            say(f"loaded {p}")
            return model.eval()
    say("WARNING: no checkpoint found; using an untrained model (numbers will be meaningless)")
    return model.eval()


def full_obs(field, data, noise, n, seed):
    """Observe every ocean pixel of field [B,L,1,H,W] (up to n of them) with the given extra noise."""
    g = torch.Generator(device=data.device).manual_seed(seed)
    ones = torch.ones_like(field[:, 0])
    return [build_obs(field[:, t], ones, data.ocean, noise, n, g) for t in range(field.shape[1])]


def score(model, data, x, u, obs, spin_up):
    A, Bg, LV = run_cycle(model, x[:, 0] * 0, u, obs)
    ts = range(spin_up, x.shape[1])
    pa = torch.stack([A[t] for t in ts], 1).flatten(0, 1)
    tr = torch.stack([x[:, t] for t in ts], 1).flatten(0, 1)
    lv = None if LV[0] is None else torch.stack([LV[t] for t in ts], 1).flatten(0, 1)
    return {"rmse": M.rmse(pa, tr, data.ocean), "bias": M.bias(pa, tr, data.ocean), "acc": M.acc(pa, tr, data.ocean),
            "coverage": M.coverage(pa, lv, tr, data.ocean), "coverage2": M.coverage(pa, lv, tr, data.ocean, k=2.0)}


def product_rmse(filled, x, data, spin_up):
    ts = range(spin_up, x.shape[1])
    return M.rmse(torch.stack([filled[:, t] for t in ts], 1).flatten(0, 1), torch.stack([x[:, t] for t in ts], 1).flatten(0, 1), data.ocean)


@torch.no_grad()
def run(cfg, data, model, n_max):
    ec = cfg.eval
    st = torch.as_tensor(data.starts("test", ec.seq_len, ec.n_seq), device=data.device)
    x, u, st = data.gather(st, ec.seq_len)
    n = data.H * data.W if n_max <= 0 else n_max
    res = {}
    for gap in ec.gap_rates:
        g = torch.Generator(device=data.device).manual_seed(1000 + int(gap * 100))       # the evaluation stage's seed
        cloudy = make_obs_seq(x, data.ocean, cfg.data.obs_noise, cfg.data.n_max, gap, g)
        Y = torch.stack([o.y_grid for o in cloudy], 1)                                     # noisy clear-sky values [B,L,1,H,W]
        Mk = torch.stack([o.mask for o in cloudy], 1)
        fs, fe = fill_spatial(Y, Mk, data.ocean), fill_eof(Y, Mk, data.ocean)
        obs = {"cloudy": cloudy,
               "filled_spatial": full_obs(fs, data, 0.0, n, 11),
               "filled_eof": full_obs(fe, data, 0.0, n, 12),
               "clean": full_obs(x, data, cfg.data.obs_noise, n, 13)}
        res[str(gap)] = {m: score(model, data, x, u, obs[m], ec.spin_up) for m in MODES}
        res[str(gap)]["product"] = {"filled_spatial": product_rmse(fs, x, data, ec.spin_up), "filled_eof": product_rmse(fe, x, data, ec.spin_up)}
        say(f"cloud {int(gap * 100)}%: " + "  ".join(f"{m} {res[str(gap)][m]['rmse']:.3f}" for m in MODES))
    return res


def write_outputs(out_dir, res):
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "experiment_gapfilled.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "experiment_gapfilled.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cloud_fraction", "observations"] + METRICS)
        for gap, r in res.items():
            for m in MODES:
                w.writerow([gap, m] + [r[m][k] for k in METRICS])
    fmt = lambda v: "-" if v is None or v != v else f"{v:.3f}"
    md = ["## LKLG RMSE with each kind of observation (lower is better)\n",
          "| Observations | " + " | ".join(f"{int(round(float(g) * 100))}% cloud" for g in res) + " |", "|---|" + "---|" * len(res)]
    for m in MODES:
        md.append(f"| {LABEL[m]} | " + " | ".join(fmt(r[m]["rmse"]) for r in res.values()) + " |")
    md += ["", "## The gap-filled products on their own (no model), RMSE against the truth\n",
           "| Product | " + " | ".join(f"{int(round(float(g) * 100))}% cloud" for g in res) + " |", "|---|" + "---|" * len(res)]
    for p in ("filled_spatial", "filled_eof"):
        md.append(f"| {LABEL[p]} | " + " | ".join(fmt(r["product"][p]) for r in res.values()) + " |")
    for gap, r in res.items():
        md += ["", f"## All scores, cloud cover {int(round(float(gap) * 100))}%\n", "| Observations | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |", "|---|---|---|---|---|---|"]
        for m in MODES:
            md.append(f"| {LABEL[m]} | " + " | ".join(fmt(r[m][k]) for k in METRICS) + " |")
    md.append("\nHow to read it: cloud-free is the best case and cloudy is the normal setting. If a filled version lands between them, the model "
              "gains from the filled pixels; if it is worse than cloudy, the filling errors are hurting (the model trusts the filled pixels as "
              "much as real ones). Coverage should be near 0.683 (1σ) and 0.954 (2σ): a drop means the model became overconfident.")
    open(os.path.join(out_dir, "experiment_gapfilled.md"), "w", encoding="utf-8").write("\n".join(md))
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. eval.n_seq=8")
    ap.add_argument("--n_max", type=int, default=0, help="observations per cycle for the filled/clean versions (0 = every ocean pixel)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    dev = get_device(cfg.run.device)
    data = OceanData(cfg.data.path, dev)
    model = load_model(cfg, data, dev)
    say(write_outputs(cfg.run.out_dir, run(cfg, data, model, a.n_max)))
    say(f"wrote {cfg.run.out_dir}/experiment_gapfilled.json / .csv / .md")


if __name__ == "__main__":
    main()
