"""
run_ablation_gain.py -- ABLATION 1: is the learned gain really needed?

Variants (all share the same stage-1 forecast model, then are trained and tested identically):

  full        attention-based low-rank learned gain            (reference LKLG)
  none        delta_z = 0, analysis = background               does observation correction matter?
  identity    delta_z = W . sum_i phi(x_i) d_i                 is attention needed, or is a simple linear correction enough?
  dense       delta_z = K d_grid with a full r x N matrix      does low rank hurt accuracy, and what does it save?
  kalman      classical reduced-order Kalman gain, latent      does the learned gain beat a classical gain?
  no_memory   attention gain without the memory tokens         is the memory mechanism needed?

Reported for every variant and cloud level: RMSE, bias, anomaly correlation, 1-sigma and 2-sigma coverage;
and the cost: trainable parameters, gain buffer memory, milliseconds per field, peak memory.
With --scaling, the gain's parameters / memory / time are also measured for several grid sizes.

Usage (from the project folder):
  python scripts/run_ablation_gain.py --config configs/real.yaml
  python scripts/run_ablation_gain.py --config configs/real.yaml --variants full none kalman
  python scripts/run_ablation_gain.py --config configs/real.yaml --isolate      # also switch the refiner off for all variants
  python scripts/run_ablation_gain.py --config configs/real.yaml --scaling
  python scripts/run_ablation_gain.py --config configs/real.yaml --set train.steps_assim=300 train.steps_finetune=100   # quick test

Outputs: results/ablation_gain.json, .csv and .md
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
from ocean_da.da.cycle import make_obs_seq  # noqa: E402
from ocean_da.data.dataset import OceanData  # noqa: E402
from ocean_da.evaluation.cost import measure_cost  # noqa: E402
from ocean_da.evaluation.evaluate import evaluate  # noqa: E402
from ocean_da.evaluation.scaling import _FakeData, _time  # noqa: E402
from ocean_da.models.lklg import LKLG  # noqa: E402
from ocean_da.models.registry import build_model  # noqa: E402
from ocean_da.training.fit_kalman import fit_kalman_gain  # noqa: E402
from ocean_da.training.train_assimilation import train_assimilation  # noqa: E402
from ocean_da.training.train_forecast import train_forecast  # noqa: E402
from ocean_da.utils import get_device, say, seed_all  # noqa: E402

VARIANTS = {
    "full": dict(gain_type="attention"),
    "none": dict(gain_type="none"),
    "identity": dict(gain_type="identity"),
    "dense": dict(gain_type="dense"),
    "kalman": dict(gain_type="kalman"),
    "no_memory": dict(gain_type="attention", use_memory=False),
}
LABEL = {"full": "Full LKLG (attention, low-rank)", "none": "No gain (analysis = background)",
         "identity": "Identity / linear projection of innovation", "dense": "Dense learned gain (full r x N map)",
         "kalman": "Latent Kalman gain (classical)", "no_memory": "No attention memory"}
METRICS = ["rmse", "bias", "acc", "coverage", "coverage2"]


def gain_cost(model):
    """Trainable parameters and fixed buffers (bytes) of the gain module alone."""
    g = model.gain
    if g is None:
        return {"gain_params": 0, "gain_buffer_bytes": 0}
    return {"gain_params": sum(p.numel() for p in g.parameters()),
            "gain_buffer_bytes": sum(b.numel() * b.element_size() for b in g.buffers())}


def make_cfg(base, variant, isolate):
    cfg = copy.deepcopy(base)
    for k, v in VARIANTS[variant].items():
        setattr(cfg.model, k, v)
    if isolate:
        cfg.model.use_refiner = False
    cfg.run.name = f"abl_gain_{variant}"
    return cfg


def load_stage1(model, path, dev):
    """Copy the shared stage-1 weights into a variant (only the gain / refiner differ between variants)."""
    missing, unexpected = model.load_state_dict(torch.load(path, map_location=dev), strict=False)
    bad = [k for k in missing if not (k.startswith("gain.") or k.startswith("refiner."))]
    if bad:
        raise RuntimeError(f"stage-1 weights do not fit this model, missing {bad[:3]}")


def train_variant(cfg, data, dev, stage1_path, variant):
    seed_all(cfg.run.seed)
    model = build_model("lklg", cfg, data).to(dev)
    load_stage1(model, stage1_path, dev)
    if variant == "none":                       # nothing to train after stage 1: analysis = background
        return model
    tc = cfg.train
    if variant == "kalman":
        fit_kalman_gain(model, data, cfg)
    train_assimilation(model, data, cfg, tc.steps_assim, tc.lr_assim, tc.unroll, f"{variant}/assim")
    if variant == "kalman":
        fit_kalman_gain(model, data, cfg)
    train_assimilation(model, data, cfg, tc.steps_finetune, tc.lr_finetune, tc.unroll_finetune, f"{variant}/finetune")
    best = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_best.pt")
    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=dev))
    if variant == "kalman":                     # D and P must describe the weights we are about to test
        fit_kalman_gain(model, data, cfg)
    return model


def scaling_rows(base, variants, dev, isolate):
    """Gain cost versus grid size, untrained weights (cost does not depend on training)."""
    rows = []
    for g in base.eval.scaling_grids:
        H = W = int(g)
        fd = _FakeData(H, W, base.data.n_drivers, dev)
        x = fd.chl[:1].unsqueeze(1)
        obs = make_obs_seq(x.unsqueeze(1), fd.ocean, base.data.obs_noise, base.data.n_max, 0.5)[0]
        for v in variants:
            cfg = make_cfg(base, v, isolate)
            m = LKLG(cfg, H, W, cfg.data.n_drivers, fd.ocean).to(dev).eval()
            if v == "kalman":
                m.gain.set_statistics(torch.randn(H * W, cfg.model.r, device=dev), torch.eye(cfg.model.r, device=dev))
            u = fd.drivers[:1]
            st = m.init_state(x * 0, u)
            with torch.no_grad():
                ms = _time(lambda: m.step(st, u, obs))
            rows.append({"grid": f"{H}x{W}", "N": H * W, "variant": v, "ms_step": ms, **gain_cost(m)})
    return rows


def write_outputs(out_dir, res, gaps, scaling):
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"variants": res, "scaling": scaling}, open(os.path.join(out_dir, "ablation_gain.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "ablation_gain.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "cloud_fraction"] + METRICS + ["params_total", "gain_params", "gain_buffer_kb", "ms_field", "peak_mb"])
        for v, r in res.items():
            for gap in gaps:
                s = r["scores"][str(gap)]["lklg"]
                w.writerow([v, gap] + [s.get(k) for k in METRICS] +
                           [r["cost"]["params"], r["gain_params"], round(r["gain_buffer_bytes"] / 1024, 1),
                            round(r["cost"]["ms_field"], 2), round(r["cost"]["peak_mb"], 1)])
    md = []
    for gap in gaps:
        md.append(f"## Cloud cover {int(round(gap * 100))}%\n")
        md.append("| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Params | Gain params | Gain buffers (KB) | ms/field | Peak MB |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for v, r in res.items():
            s = r["scores"][str(gap)]["lklg"]
            f3 = lambda k: "-" if s.get(k) is None or s[k] != s[k] else f"{s[k]:.3f}"
            md.append(f"| {LABEL[v]} | {f3('rmse')} | {f3('bias')} | {f3('acc')} | {f3('coverage')} | {f3('coverage2')} | "
                      f"{r['cost']['params']:,} | {r['gain_params']:,} | {r['gain_buffer_bytes'] / 1024:.0f} | "
                      f"{r['cost']['ms_field']:.1f} | {r['cost']['peak_mb']:.0f} |")
        md.append("")
    md.append("Coverage should be near 0.683 (1σ) and 0.954 (2σ). Bias near 0 is best.\n")
    if scaling:
        md.append("## Gain cost versus grid size\n")
        md.append("| Grid | Variant | Gain params | Gain buffers (KB) | ms per step |")
        md.append("|---|---|---|---|---|")
        for r in scaling:
            md.append(f"| {r['grid']} | {r['variant']} | {r['gain_params']:,} | {r['gain_buffer_bytes'] / 1024:.0f} | {r['ms_step']:.1f} |")
    open(os.path.join(out_dir, "ablation_gain.md"), "w", encoding="utf-8").write("\n".join(md))
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.steps_assim=300")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--isolate", action="store_true", help="switch the refiner off in every variant, so only the gain differs")
    ap.add_argument("--scaling", action="store_true", help="also measure gain cost versus grid size")
    ap.add_argument("--retrain-stage1", action="store_true", help="ignore a saved stage-1 checkpoint and train it again")
    a = ap.parse_args()

    base = load_config(a.config, a.set)
    dev = get_device(base.run.device)
    seed_all(base.run.seed)
    data = OceanData(base.data.path, dev)
    os.makedirs(base.run.ckpt_dir, exist_ok=True)

    # stage 1 (forecast only) does not involve the gain, so it is trained once and shared by every variant
    stage1 = os.path.join(base.run.ckpt_dir, f"abl_gain_stage1_{base.run.name}.pt")
    if os.path.exists(stage1) and not a.retrain_stage1:
        say(f"reusing shared stage-1 model {stage1}")
    else:
        cfg0 = make_cfg(base, "full", a.isolate)
        m0 = build_model("lklg", cfg0, data).to(dev)
        train_forecast(m0, data, cfg0)
        torch.save(m0.state_dict(), stage1)

    res = {}
    for v in a.variants:
        say(f"=== variant: {v} ({LABEL[v]}) ===")
        cfg = make_cfg(base, v, a.isolate)
        model = train_variant(cfg, data, dev, stage1, v)
        out = evaluate(cfg, data, {"lklg": model})
        cost = measure_cost(model, data, cfg)
        res[v] = {"scores": {str(k): s for k, s in out["scores"].items()}, "cost": cost, **gain_cost(model)}
        s = res[v]["scores"][str(cfg.eval.gap_rates[len(cfg.eval.gap_rates) // 2])]["lklg"]
        say(f"{v}: rmse {s['rmse']:.4f}  acc {s['acc']:.3f}  params {cost['params']:,}")

    scaling = scaling_rows(base, a.variants, dev, a.isolate) if a.scaling else []
    say(write_outputs(base.run.out_dir, res, base.eval.gap_rates, scaling))
    say(f"wrote {base.run.out_dir}/ablation_gain.json / .csv / .md")


if __name__ == "__main__":
    main()
