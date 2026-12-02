"""
run_ablation_koopman.py -- ABLATION 2: are stable, exactly solved linear latent dynamics needed?

Variants (each is trained from scratch through all three stages, because the dynamics are trained in stage 1):

  full              stable Koopman K = S - S^T - L L^T - eps I, solved by the matrix exponential   (reference)
  no_reg            same, but the Koopman regulariser (lam_koopman) is removed
  unstable          unconstrained K (no stability guarantee)
  mlp               generic MLP update  z' = z + MLP([z, u])
  gru               GRU update          z' = GRUCell(u, z)
  no_forcing        the driver forcing term Gamma u is removed from the latent dynamics
  no_drivers        all driver channels set to zero everywhere (encoder, forcing, decoder, bloom head)
  no_bloom          the nonlinear bloom head is switched off
  no_bloom_refiner  bloom head AND refiner switched off (does anything compensate for linear dynamics?)

Besides the assimilation scores (RMSE, bias, ACC, 1-sigma / 2-sigma coverage, bloom F1) it reports:
  * long forecast skill: forecast-only RMSE at several lead times, starting from the true field
  * stability: largest real part of the eigenvalues of K, and the largest latent magnitude during the forecast

Usage (from the project folder):
  python scripts/run_ablation_koopman.py --config configs/real.yaml --variants full unstable
  python scripts/run_ablation_koopman.py --config configs/real.yaml                       # all variants (long)
  python scripts/run_ablation_koopman.py --config configs/real.yaml --set train.steps_forecast=300 train.steps_assim=300 train.steps_finetune=100

Outputs: results/ablation_koopman.json, .csv and .md   (several runs can be merged: results of earlier runs are kept)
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
from ocean_da.evaluation.evaluate import evaluate  # noqa: E402
from ocean_da.models.lklg import State  # noqa: E402
from ocean_da.models.registry import build_model  # noqa: E402
from ocean_da.training.train_assimilation import train_assimilation  # noqa: E402
from ocean_da.training.train_forecast import train_forecast  # noqa: E402
from ocean_da.utils import get_device, say, seed_all  # noqa: E402

# model-config overrides, train-config overrides, zero the drivers?
VARIANTS = {
    "full": ({}, {}, False),
    "no_reg": ({}, {"lam_koopman": 0.0}, False),
    "unstable": ({"dynamics": "unstable"}, {}, False),
    "mlp": ({"dynamics": "mlp"}, {}, False),
    "gru": ({"dynamics": "gru"}, {}, False),
    "no_forcing": ({"use_forcing": False}, {}, False),
    "no_drivers": ({}, {}, True),
    "no_bloom": ({"use_bloom": False}, {}, False),
    "no_bloom_refiner": ({"use_bloom": False, "use_refiner": False}, {}, False),
}
LABEL = {"full": "Full Koopman LKLG (stable, exact)", "no_reg": "No Koopman regulariser",
         "unstable": "Unstable Koopman (unconstrained K)", "mlp": "Unconstrained MLP latent update",
         "gru": "GRU latent update", "no_forcing": "No forcing term (Gamma u)",
         "no_drivers": "No driver inputs at all", "no_bloom": "No bloom head",
         "no_bloom_refiner": "No bloom head, no refiner"}
METRICS = ["rmse", "bias", "acc", "coverage", "coverage2", "f1"]
LEADS = [1, 3, 5, 10, 20, 30, 40]


def make_cfg(base, variant):
    cfg = copy.deepcopy(base)
    mo, to, _ = VARIANTS[variant]
    for k, v in mo.items():
        setattr(cfg.model, k, v)
    for k, v in to.items():
        setattr(cfg.train, k, v)
    cfg.run.name = f"abl_koop_{variant}"
    return cfg


@torch.no_grad()
def long_forecast(model, data, L=40, n=8):
    """Forecast-only (no observations) from the TRUE first field. Returns RMSE per lead and the largest |z|."""
    model.eval()
    a, b = data.range("test")
    L = min(L, b - a)
    st = torch.as_tensor(data.starts("test", L, n), device=data.device)
    x, u, _ = data.gather(st, L)
    state = model.init_state(x[:, 0], u[:, 0])
    rm, zmax = {}, 0.0
    for t in range(1, L):
        z_b, x_b, _ = model.forecast_step(state, u[:, t])
        state = State(z_b, x_b)
        zmax = max(zmax, float(z_b.abs().max()))
        if t in LEADS:
            r = M.rmse(x_b, x[:, t], data.ocean)
            rm[str(t)] = r if r == r and r < 1e6 else float("inf")
    return {"lead_rmse": rm, "z_abs_max": zmax if zmax == zmax else float("inf")}


def run_variant(base, v, data, dev):
    cfg = make_cfg(base, v)
    saved = data.drivers
    if VARIANTS[v][2]:
        data.drivers = torch.zeros_like(saved)
    try:
        seed_all(cfg.run.seed)
        model = build_model("lklg", cfg, data).to(dev)
        tc = cfg.train
        train_forecast(model, data, cfg)
        train_assimilation(model, data, cfg, tc.steps_assim, tc.lr_assim, tc.unroll, f"{v}/assim")
        train_assimilation(model, data, cfg, tc.steps_finetune, tc.lr_finetune, tc.unroll_finetune, f"{v}/finetune")
        best = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_best.pt")
        if os.path.exists(best):
            model.load_state_dict(torch.load(best, map_location=dev))
        out = evaluate(cfg, data, {"lklg": model})
        cost = measure_cost(model, data, cfg)
        ev = model.koopman.eigenvalues().real.max().item()
        res = {"scores": {str(k): s for k, s in out["scores"].items()}, "cost": cost,
               "max_eig_real": None if ev != ev else ev, "forecast": long_forecast(model, data)}
    finally:
        data.drivers = saved
    return res


def write_outputs(out_dir, res, gaps):
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "ablation_koopman.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "ablation_koopman.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "cloud_fraction"] + METRICS + ["params", "ms_field", "max_eig_real", "z_abs_max"])
        for v, r in res.items():
            for gap in gaps:
                s = r["scores"][str(gap)]["lklg"]
                w.writerow([v, gap] + [s.get(k) for k in METRICS] +
                           [r["cost"]["params"], round(r["cost"]["ms_field"], 2), r["max_eig_real"], r["forecast"]["z_abs_max"]])
    fmt = lambda x: "-" if x is None or x != x else ("inf" if x == float("inf") else f"{x:.3f}")
    md = []
    for gap in gaps:
        md += [f"## Assimilation scores, cloud cover {int(round(gap * 100))}%\n",
               "| Variant | RMSE | Bias | ACC | Cov 1σ | Cov 2σ | Bloom F1 | Params | ms/field |",
               "|---|---|---|---|---|---|---|---|---|"]
        for v, r in res.items():
            s = r["scores"][str(gap)]["lklg"]
            md.append(f"| {LABEL[v]} | " + " | ".join(fmt(s.get(k)) for k in METRICS) +
                      f" | {r['cost']['params']:,} | {r['cost']['ms_field']:.1f} |")
        md.append("")
    leads = [str(t) for t in LEADS if any(str(t) in r["forecast"]["lead_rmse"] for r in res.values())]
    md += ["## Forecast-only RMSE by lead time (days), starting from the true field\n",
           "| Variant | " + " | ".join(f"day {t}" for t in leads) + " | max Re(λ) of K | max abs(z) |",
           "|---|" + "---|" * (len(leads) + 2)]
    for v, r in res.items():
        md.append(f"| {LABEL[v]} | " + " | ".join(fmt(r["forecast"]["lead_rmse"].get(t)) for t in leads) +
                  f" | {fmt(r['max_eig_real'])} | {fmt(r['forecast']['z_abs_max'])} |")
    md.append("\nA stable Koopman model has max Re(λ) below 0 (at most -eps). Positive values, or a huge max abs(z), mean the latent can blow up. "
              "Coverage should be near 0.683 (1σ) and 0.954 (2σ).")
    open(os.path.join(out_dir, "ablation_koopman.md"), "w", encoding="utf-8").write("\n".join(md))
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.steps_assim=300")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--fresh", action="store_true", help="ignore results of earlier runs instead of merging with them")
    a = ap.parse_args()

    base = load_config(a.config, a.set)
    dev = get_device(base.run.device)
    data = OceanData(base.data.path, dev)
    os.makedirs(base.run.ckpt_dir, exist_ok=True)
    jp = os.path.join(base.run.out_dir, "ablation_koopman.json")
    res = json.load(open(jp)) if (os.path.exists(jp) and not a.fresh) else {}
    for v in a.variants:
        say(f"=== variant: {v} ({LABEL[v]}) ===")
        res[v] = run_variant(base, v, data, dev)
        s = res[v]["scores"][str(base.eval.gap_rates[len(base.eval.gap_rates) // 2])]["lklg"]
        say(f"{v}: rmse {s['rmse']:.4f}  acc {s['acc']:.3f}  max Re(lambda) {res[v]['max_eig_real']}")
        res = {k: res[k] for k in VARIANTS if k in res}               # keep a fixed order
        write_outputs(base.run.out_dir, res, base.eval.gap_rates)     # save after every variant (safe to stop early)
    say(write_outputs(base.run.out_dir, res, base.eval.gap_rates))
    say(f"wrote {base.run.out_dir}/ablation_koopman.json / .csv / .md")


if __name__ == "__main__":
    main()
