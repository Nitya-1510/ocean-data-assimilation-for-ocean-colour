"""
run_ablation_gain_rank.py -- ABLATION 4: is the LOW-RANK correction a meaningful design choice?

The attention gain makes the latent correction   dz = U(z_b) (V^T d)   with U of size r x r'.  Here r' (the gain rank)
is varied and compared with a dense gain (a full r x N map from the innovation to the latent state):

  rank_1, rank_4, rank_8, rank_16, rank_32 (default), rank_64 (r' = r)    attention gain, rank r'
  dense                                                                   full r x N linear gain (no low-rank structure)

Stage 1 (forecast pre-training, no observations) never touches the gain, so it is trained ONCE and its weights are copied into
every variant; each variant then trains stages 2 and 3 (assimilation) from the same start. Same data, seeds, masks and noise.

Reported for each variant: analysis RMSE, bias, ACC, coverage 1 sigma / 2 sigma (every cloud level), total parameters,
gain parameters and gain memory (MB, 4 bytes per parameter), peak memory (MB) and inference time per cycle (ms).

Usage (from the project folder):
  python scripts/run_ablation_gain_rank.py --config configs/real.yaml
  python scripts/run_ablation_gain_rank.py --config configs/real.yaml --variants rank_4 rank_16 dense
  python scripts/run_ablation_gain_rank.py --config configs/real.yaml --set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100

Outputs: results/ablation_gain_rank.json, .csv and .md   (several runs can be merged: earlier results are kept)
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
from ocean_da.evaluation.cost import measure_cost  # noqa: E402
from ocean_da.evaluation.evaluate import evaluate  # noqa: E402
from ocean_da.models.registry import build_model  # noqa: E402
from ocean_da.training.train_assimilation import train_assimilation  # noqa: E402
from ocean_da.training.train_forecast import train_forecast  # noqa: E402
from ocean_da.utils import get_device, say, seed_all  # noqa: E402

RANKS = [1, 4, 8, 16, 32, 64]
VARIANTS = [f"rank_{k}" for k in RANKS] + ["dense"]
METRICS = ["rmse", "bias", "acc", "coverage", "coverage2"]


def label(v):
    return "Dense gain (r x N)" if v == "dense" else f"Low-rank gain, r' = {v.split('_')[1]}"


def make_cfg(base, v):
    cfg = copy.deepcopy(base)
    if v == "dense":
        cfg.model.gain_type = "dense"
    else:
        cfg.model.gain_type = "attention"
        cfg.model.rank_gain = int(v.split("_")[1])
    cfg.run.name = f"abl_rank_{v}"
    return cfg


def stage1_weights(model):
    """Everything except the gain: the gain is not used (and not changed) by forecast-only training."""
    return {k: t.clone() for k, t in model.state_dict().items() if not k.startswith("gain.")}


def load_stage1(model, w):
    missing, unexpected = model.load_state_dict(w, strict=False)
    bad = [k for k in missing if not k.startswith("gain.")]
    if bad or unexpected:
        raise RuntimeError(f"stage-1 weights do not fit: missing {bad}, unexpected {unexpected}")


def run_variant(base, v, data, dev, w1):
    cfg = make_cfg(base, v)
    seed_all(cfg.run.seed)
    model = build_model("lklg", cfg, data).to(dev)
    load_stage1(model, w1)
    tc = cfg.train
    train_assimilation(model, data, cfg, tc.steps_assim, tc.lr_assim, tc.unroll, f"{v}/assim")
    train_assimilation(model, data, cfg, tc.steps_finetune, tc.lr_finetune, tc.unroll_finetune, f"{v}/finetune")
    best = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_best.pt")
    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=dev))
    out = evaluate(cfg, data, {"lklg": model})
    cost = measure_cost(model, data, cfg)
    gp = sum(p.numel() for p in model.gain.parameters())
    return {"scores": {str(k): s for k, s in out["scores"].items()}, "cost": cost,
            "gain_params": gp, "gain_mb": 4 * gp / 1e6}


def write_outputs(out_dir, res, gaps, rdim=64):
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "ablation_gain_rank.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "ablation_gain_rank.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "cloud_fraction"] + METRICS + ["params", "gain_params", "gain_mb", "peak_mb", "ms_cycle"])
        for v, r in res.items():
            for gap in gaps:
                s = r["scores"][str(gap)]["lklg"]
                w.writerow([v, gap] + [s.get(k) for k in METRICS] + [r["cost"]["params"], r["gain_params"], round(r["gain_mb"], 3),
                                                                      round(r["cost"]["peak_mb"], 1), round(r["cost"]["ms_field"], 2)])
    fmt = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    md = []
    for gap in gaps:
        md += [f"## Gain rank, cloud cover {int(round(gap * 100))}%\n",
               "| Gain | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain MB | Peak MB | ms / cycle |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for v, r in res.items():
            s = r["scores"][str(gap)]["lklg"]
            md.append(f"| {label(v)} | " + " | ".join(fmt(s.get(k)) for k in METRICS) +
                      f" | {r['cost']['params']:,} | {r['gain_params']:,} | {r['gain_mb']:.2f} | {r['cost']['peak_mb']:.0f} | {r['cost']['ms_field']:.1f} |")
        md.append("")
    if "dense" in res and any(k.startswith("rank_") for k in res):
        att = {k: v["gain_params"] for k, v in res.items() if k.startswith("rank_")}
        md += ["## Why the gain cost matters: gain parameters as the grid grows\n",
               "The dense gain has r x N parameters, so it grows with the number of pixels N. The attention gain reads pixel coordinates, "
               "so its size does not depend on N. At small grids the dense gain can be the smaller of the two.\n",
               "| Grid | N pixels | Dense gain params | " + " | ".join(f"r' = {k.split('_')[1]}" for k in att) + " |",
               "|---|---|---|" + "---|" * len(att)]
        for g in (32, 48, 128, 256, 512):
            md.append(f"| {g} x {g} | {g * g:,} | {rdim * g * g:,} | " + " | ".join(f"{v:,}" for v in att.values()) + " |")
        md.append("")
    md.append("If a small rank (r' = 8 or 16) gives nearly the same RMSE as the dense gain with far less memory and time, the low-rank "
              "correction is a sound design choice. Coverage should be near 0.683 (1σ) and 0.954 (2σ). Peak MB on a CPU is coarse.")
    open(os.path.join(out_dir, "ablation_gain_rank.md"), "w", encoding="utf-8").write("\n".join(md))
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.steps_assim=300")
    ap.add_argument("--variants", nargs="*", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--fresh", action="store_true", help="ignore results of earlier runs instead of merging with them")
    a = ap.parse_args()

    base = load_config(a.config, a.set)
    dev = get_device(base.run.device)
    data = OceanData(base.data.path, dev)
    os.makedirs(base.run.ckpt_dir, exist_ok=True)
    jp = os.path.join(base.run.out_dir, "ablation_gain_rank.json")
    res = json.load(open(jp)) if (os.path.exists(jp) and not a.fresh) else {}

    say("=== stage 1 (forecast pre-training), shared by every variant ===")
    seed_all(base.run.seed)
    m1 = build_model("lklg", base, data).to(dev)
    train_forecast(m1, data, base)
    w1 = stage1_weights(m1)
    del m1

    gaps = base.eval.gap_rates
    for v in a.variants:
        say(f"=== variant: {v} ({label(v)}) ===")
        res[v] = run_variant(base, v, data, dev, w1)
        s = res[v]["scores"][str(gaps[len(gaps) // 2])]["lklg"]
        say(f"{v}: rmse {s['rmse']:.4f}  acc {s['acc']:.3f}  gain params {res[v]['gain_params']:,}")
        res = {k: res[k] for k in VARIANTS if k in res}
        write_outputs(base.run.out_dir, res, gaps, base.model.r)                # save after every variant (safe to stop early)
    say(write_outputs(base.run.out_dir, res, gaps, base.model.r))
    say(f"wrote {base.run.out_dir}/ablation_gain_rank.json / .csv / .md")


if __name__ == "__main__":
    main()
