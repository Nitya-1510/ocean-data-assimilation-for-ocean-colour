"""
run.py -- the single entry point. Stages (run in this order, or `all`):

  data     make (or check) data/processed/dataset.npz        (synthetic demo, or real if you built it)
  train    stage 1 forecast pretrain -> stage 2 assimilation -> stage 3 long-unroll fine-tune
  eval     score LKLG and every baseline on identical test cases, plus calibration and cost
  scaling  cost-versus-grid-size study (the headline experiment)
  demo     build demo/site/ (the web pages) from YOUR trained model and the numbers in results/
  all      data -> train -> eval -> scaling -> demo

Examples
  python run.py --config configs/lklg_quick.yaml --stage all
  python run.py --config configs/lklg.yaml --stage train --set train.steps_assim=4000
"""
import argparse
import json
import os

import numpy as np
import torch

from config import load_config
from ocean_da.data.dataset import OceanData
from ocean_da.data.synthetic import make_synthetic
from ocean_da.evaluation.cost import measure_cost
from ocean_da.evaluation.evaluate import build_methods, evaluate
from ocean_da.evaluation.scaling import scaling_study
from ocean_da.models.registry import build_model
from ocean_da.reports import tables
from ocean_da.training.train_assimilation import train_assimilation
from ocean_da.training.train_forecast import train_forecast
from ocean_da.utils import count_params, get_device, say, seed_all


def _synthetic_meta(cfg):
    """The settings a synthetic dataset was generated with; stored in the file so a stale one is detected."""
    dc = cfg.data
    return np.array([dc.T, dc.H, dc.W, dc.n_drivers, dc.obs_noise, cfg.run.seed, dc.gap], dtype=np.float64)


def _synthetic_is_stale(cfg):
    """True if the saved synthetic dataset was made with different settings (e.g. by the quick config, T=900)."""
    with np.load(cfg.data.path) as z:
        if "meta" in z.files:
            return not np.allclose(z["meta"], _synthetic_meta(cfg))
        # older files have no meta: compare what the arrays can tell us
        return z["chl"].shape != (cfg.data.T, cfg.data.H, cfg.data.W) or z["drivers"].shape[1] != cfg.data.n_drivers


def stage_data(cfg):
    stale = cfg.data.source == "synthetic" and os.path.exists(cfg.data.path) and _synthetic_is_stale(cfg)
    if stale:
        say(f"existing {cfg.data.path} was generated with different settings than this config: regenerating")
    if cfg.data.source == "synthetic" and (stale or not os.path.exists(cfg.data.path)):
        os.makedirs(os.path.dirname(cfg.data.path), exist_ok=True)
        d = make_synthetic(cfg.data.T, cfg.data.H, cfg.data.W, cfg.data.n_drivers,
                           cfg.data.obs_noise, cfg.run.seed, cfg.data.gap)
        np.savez(cfg.data.path, meta=_synthetic_meta(cfg), **d)
        say(f"wrote synthetic dataset -> {cfg.data.path}")
    elif not os.path.exists(cfg.data.path):
        raise FileNotFoundError(f"{cfg.data.path} missing: run scripts/build_dataset.py first (see README)")
    else:
        say(f"using existing dataset {cfg.data.path}")


def stage_train(cfg, data, dev):
    model = build_model("lklg", cfg, data).to(dev)
    say(f"LKLG parameters: {count_params(model):,}")
    train_forecast(model, data, cfg)
    train_assimilation(model, data, cfg, cfg.train.steps_assim, cfg.train.lr_assim, cfg.train.unroll, "assim")
    train_assimilation(model, data, cfg, cfg.train.steps_finetune, cfg.train.lr_finetune,
                       cfg.train.unroll_finetune, "finetune")
    os.makedirs(cfg.run.ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_last.pt"))
    return model


def load_best(cfg, data, dev):
    model = build_model("lklg", cfg, data).to(dev)
    for tag in ("best", "last"):
        p = os.path.join(cfg.run.ckpt_dir, f"{cfg.run.name}_{tag}.pt")
        if os.path.exists(p):
            model.load_state_dict(torch.load(p, map_location=dev))
            say(f"loaded {p}")
            return model
    say("WARNING: no checkpoint found; evaluating an untrained model")
    return model


def stage_eval(cfg, data, dev, model):
    methods = build_methods(cfg, data, model)
    out = evaluate(cfg, data, methods)
    out["cost"] = {n: measure_cost(m, data, cfg) for n, m in methods.items()}
    out["eigenvalues_real"] = model.koopman.eigenvalues().real.max().item()
    os.makedirs(cfg.run.out_dir, exist_ok=True)
    out["scores"] = {str(k): v for k, v in out["scores"].items()}
    json.dump(out, open(os.path.join(cfg.run.out_dir, f"{cfg.run.name}_eval.json"), "w"), indent=2)
    sc = {float(k): v for k, v in out["scores"].items()}
    md = "## RMSE\n" + tables.scores_table(sc, "rmse") + "\n\n## Coverage (1 sigma)\n" + \
         tables.scores_table(sc, "coverage") + \
         "\n\n## Bloom detection (pixel above threshold): F1\n" + tables.scores_table(sc, "f1") + \
         "\n\n## Bloom detection: precision\n" + tables.scores_table(sc, "precision") + \
         "\n\n## Bloom detection: recall\n" + tables.scores_table(sc, "recall") + "\n\n## Cost\n" + tables.cost_table(out["cost"])
    open(os.path.join(cfg.run.out_dir, f"{cfg.run.name}_eval.md"), "w").write(md)
    say(md)


def stage_scaling(cfg, dev):
    rows = scaling_study(cfg, dev)
    tables.write_csv(rows, os.path.join(cfg.run.out_dir, f"{cfg.run.name}_scaling.csv"))
    md = tables.scaling_table(rows)
    open(os.path.join(cfg.run.out_dir, f"{cfg.run.name}_scaling.md"), "w").write(md)
    say(md)


def stage_demo(cfg_path, sets=None):
    """Bake the trained model's real outputs plus results/*_eval.json and *_scaling.csv into demo/site/."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("export_static", os.path.join("demo", "export_static.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not cfg_path:
        print("NOTE: no --config given, using configs/lklg_medium.yaml (synthetic). For real data pass --config configs/real.yaml")
    mod.main(cfg_path or "configs/lklg_medium.yaml", sets)
    say("open demo/site/LKLG_demo.html in your browser (single file, both pages)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", default="all", choices=["data", "train", "eval", "scaling", "demo", "all"])
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.steps_assim=100")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    seed_all(cfg.run.seed)
    dev = get_device(cfg.run.device)
    say(f"device: {dev}")
    s = a.stage
    if s == "demo":
        stage_demo(a.config, a.set)
        return
    if s != "scaling":
        stage_data(cfg)   # no-op if the dataset already exists
    if s == "data":
        return
    data = OceanData(cfg.data.path, dev) if s != "scaling" else None
    model = None
    if s in ("train", "all"):
        model = stage_train(cfg, data, dev)
    if s in ("eval", "all"):
        model = load_best(cfg, data, dev)
        stage_eval(cfg, data, dev, model)
    if s in ("scaling", "all"):
        stage_scaling(cfg, dev)
    if s == "all":
        stage_demo(a.config, a.set)


if __name__ == "__main__":
    main()
