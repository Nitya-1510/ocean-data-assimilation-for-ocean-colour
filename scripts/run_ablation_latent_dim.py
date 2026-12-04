"""
run_ablation_latent_dim.py -- ABLATION 3: capacity vs cost. How big must the latent state be?

Each latent size r is trained from scratch through all three stages (the encoder, Koopman matrix K and the
gain all depend on r). Everything else is identical. The gain rank r' is capped at r (a rank above the
latent size means nothing), so r=16 uses r'=16 and r>=32 keeps the configured rank.

For every r it reports:
  * analysis RMSE and bias, anomaly correlation (ACC), coverage at 1 sigma and 2 sigma  (per cloud level)
  * forecast-only RMSE at 1, 3, 5 and 10 days, starting from the true field
  * parameters, latent-state size (r), inference time per cycle (ms/field), peak memory (MB)
  * for reference: the SAME cost measured for EnOI with the explicit N x N covariance B

Usage (from the project folder):
  python scripts/run_ablation_latent_dim.py --config configs/real.yaml
  python scripts/run_ablation_latent_dim.py --config configs/real.yaml --dims 16 64
  python scripts/run_ablation_latent_dim.py --config configs/real.yaml --dims 256        # the optional extra point
  python scripts/run_ablation_latent_dim.py --config configs/real.yaml --set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100

Outputs: results/ablation_latent_dim.json, .csv and .md   (several runs can be merged: earlier results are kept)
"""
import argparse
import copy
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config  # noqa: E402
from ocean_da.data.dataset import OceanData  # noqa: E402
from ocean_da.evaluation import metrics as M  # noqa: E402
from ocean_da.evaluation.cost import measure_cost  # noqa: E402
from ocean_da.evaluation.evaluate import build_methods, evaluate  # noqa: E402
from ocean_da.models.lklg import State  # noqa: E402
from ocean_da.models.registry import build_model  # noqa: E402
from ocean_da.training.train_assimilation import train_assimilation  # noqa: E402
from ocean_da.training.train_forecast import train_forecast  # noqa: E402
from ocean_da.utils import get_device, say, seed_all  # noqa: E402

DIMS = [16, 32, 64, 128, 256]
DEFAULT_DIMS = [16, 32, 64, 128]                      # 256 is optional: ask for it with --dims 256
LEADS = [1, 3, 5, 10]
METRICS = ["rmse", "bias", "acc", "coverage", "coverage2"]


def make_cfg(base, r):
    cfg = copy.deepcopy(base)
    cfg.model.r = r
    cfg.model.rank_gain = min(base.model.rank_gain, r)    # rank cannot exceed the latent size
    cfg.run.name = f"abl_latent_r{r}"
    return cfg


@torch.no_grad()
def forecast_only(model, data, L=11, n=8):
    """Forecast-only (no observations) from the TRUE first field. RMSE at each lead in LEADS."""
    model.eval()
    a, b = data.range("test")
    L = min(L, b - a)
    st = torch.as_tensor(data.starts("test", L, n), device=data.device)
    x, u, _ = data.gather(st, L)
    state = model.init_state(x[:, 0], u[:, 0])
    out = {}
    for t in range(1, L):
        z_b, x_b, _ = model.forecast_step(state, u[:, t])
        state = State(z_b, x_b)
        if t in LEADS:
            r = M.rmse(x_b, x[:, t], data.ocean)
            out[str(t)] = r if r == r and r < 1e6 else float("inf")
    return out


def run_dim(base, r, data, dev):
    cfg = make_cfg(base, r)
    seed_all(cfg.run.seed)
    model = build_model("lklg", cfg, data).to(dev)
    tc = cfg.train
    train_forecast(model, data, cfg)
    train_assimilation(model, data, cfg, tc.steps_assim, tc.lr_assim, tc.unroll, f"r{r}/assim")
    train_assimilation(model, data, cfg, tc.steps_finetune, tc.lr_finetune, tc.unroll_finetune, f"r{r}/finetune")
    best = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_best.pt")
    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=dev))
    out = evaluate(cfg, data, {"lklg": model})
    return {"r": r, "rank_gain": cfg.model.rank_gain,
            "scores": {str(k): s for k, s in out["scores"].items()},
            "cost": measure_cost(model, data, cfg), "forecast": forecast_only(model, data)}


def explicit_enoi_cost(base, data):
    """Reference: EnOI with the explicit N x N covariance B (what LKLG replaces)."""
    m = build_methods(base, data, None, explicit_B=True).get("enoi")
    return measure_cost(m, data, base) if m is not None else None


def write_outputs(out_dir, res, ref, gaps):
    os.makedirs(out_dir, exist_ok=True)
    keys = sorted(res, key=int)
    json.dump({"runs": res, "explicit_enoi": ref}, open(os.path.join(out_dir, "ablation_latent_dim.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "ablation_latent_dim.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "cloud_fraction"] + METRICS + [f"forecast_day{t}" for t in LEADS] + ["params", "ms_field", "peak_mb"])
        for k in keys:
            r = res[k]
            for gap in gaps:
                s = r["scores"][str(gap)]["lklg"]
                w.writerow([r["r"], gap] + [s.get(m) for m in METRICS] + [r["forecast"].get(str(t)) for t in LEADS] +
                           [r["cost"]["params"], round(r["cost"]["ms_field"], 2), round(r["cost"]["peak_mb"], 1)])
    fmt = lambda x: "-" if x is None or x != x else ("inf" if x == float("inf") else f"{x:.3f}")
    md = []
    for gap in gaps:
        md += [f"## Analysis scores, cloud cover {int(round(gap * 100))}%\n",
               "| Latent size r | RMSE | Bias | ACC | Cov 1σ | Cov 2σ |", "|---|---|---|---|---|---|"]
        for k in keys:
            s = res[k]["scores"][str(gap)]["lklg"]
            md.append(f"| {k} | " + " | ".join(fmt(s.get(m)) for m in METRICS) + " |")
        md.append("")
    md += ["## Forecast-only RMSE by lead time (days), starting from the true field\n",
           "| Latent size r | " + " | ".join(f"day {t}" for t in LEADS) + " |", "|---|" + "---|" * len(LEADS)]
    for k in keys:
        md.append(f"| {k} | " + " | ".join(fmt(res[k]["forecast"].get(str(t))) for t in LEADS) + " |")
    md += ["", "## Cost\n", "| Method | Latent size | Gain rank | Params | ms / cycle | Peak MB |", "|---|---|---|---|---|---|"]
    for k in keys:
        r = res[k]
        md.append(f"| LKLG | {k} | {r['rank_gain']} | {r['cost']['params']:,} | {r['cost']['ms_field']:.1f} | {r['cost']['peak_mb']:.0f} |")
    if ref:
        md.append(f"| EnOI, explicit B | - | - | 0 | {ref['ms_field']:.1f} | {ref['peak_mb']:.0f} |")
    md.append("\nExpected pattern: error falls as r grows with diminishing returns, while LKLG stays far cheaper than the explicit-B EnOI "
              "because the gain stays low-rank. Coverage should be near 0.683 (1σ) and 0.954 (2σ). Peak MB on a CPU is coarse.")
    open(os.path.join(out_dir, "ablation_latent_dim.md"), "w", encoding="utf-8").write("\n".join(md))
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.steps_assim=300")
    ap.add_argument("--dims", nargs="*", type=int, default=DEFAULT_DIMS, choices=DIMS)
    ap.add_argument("--fresh", action="store_true", help="ignore results of earlier runs instead of merging with them")
    a = ap.parse_args()

    base = load_config(a.config, a.set)
    dev = get_device(base.run.device)
    data = OceanData(base.data.path, dev)
    os.makedirs(base.run.ckpt_dir, exist_ok=True)
    jp = os.path.join(base.run.out_dir, "ablation_latent_dim.json")
    old = json.load(open(jp)) if (os.path.exists(jp) and not a.fresh) else {}
    res, ref = old.get("runs", {}), old.get("explicit_enoi")
    if ref is None:
        ref = explicit_enoi_cost(base, data)
    gaps = base.eval.gap_rates
    for r in a.dims:
        say(f"=== latent size r = {r} ===")
        res[str(r)] = run_dim(base, r, data, dev)
        s = res[str(r)]["scores"][str(gaps[len(gaps) // 2])]["lklg"]
        say(f"r={r}: rmse {s['rmse']:.4f}  acc {s['acc']:.3f}  params {res[str(r)]['cost']['params']:,}")
        write_outputs(base.run.out_dir, res, ref, gaps)           # save after every size (safe to stop early)
    say(write_outputs(base.run.out_dir, res, ref, gaps))
    say(f"wrote {base.run.out_dir}/ablation_latent_dim.json / .csv / .md")


if __name__ == "__main__":
    main()
