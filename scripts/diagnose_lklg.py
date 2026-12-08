"""Evaluate ONLY LKLG on the project's test bench and show background vs analysis error.

    python scripts/diagnose_lklg.py --config configs/lklg_medium.yaml --set run.name=colab_medium

rmse_bg : error of the forecast (before the observations are used)
rmse    : error of the analysis (after the learned gain + refiner)
If rmse is barely below rmse_bg, the gain is not using the observations well.
If rmse_bg itself is high, the latent forecast is the weak part.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

try:  # avoids a MAGMA illegal-memory error seen with torch.linalg.solve on some Colab GPUs
    torch.backends.cuda.preferred_linalg_library("cusolver")
except Exception:
    pass

from config import load_config
from ocean_da.data.dataset import OceanData
from ocean_da.evaluation.evaluate import evaluate
from ocean_da.utils import get_device, say, seed_all
from run import load_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    seed_all(cfg.run.seed)
    dev = get_device(cfg.run.device)
    data = OceanData(cfg.data.path, dev)
    model = load_best(cfg, data, dev)
    out = evaluate(cfg, data, {"lklg": model})
    rows = ["| gap | rmse_bg (forecast) | rmse (analysis) | bias | acc | 1-sigma coverage |", "|---|---|---|---|---|---|"]
    for gap, d in out["scores"].items():
        s = d["lklg"]
        rows.append(f"| {int(gap * 100)}% | {s['rmse_bg']:.3f} | {s['rmse']:.3f} | {s['bias']:.3f} | "
                    f"{s['acc']:.3f} | {s['coverage']} |")
    say("\n" + "\n".join(rows))


if __name__ == "__main__":
    main()
