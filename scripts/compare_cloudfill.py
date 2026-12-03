"""Compare DINEOF / DINCAE / spatiotemporal gap filling with LKLG on the project's own test bench.

    python scripts/compare_cloudfill.py --config configs/lklg_quick.yaml
    python scripts/compare_cloudfill.py --config configs/lklg.yaml --methods spatiotemporal dineof dincae lklg

Needs a trained LKLG checkpoint (checkpoints/<run.name>_best.pt or _last.pt), otherwise the 'lklg'
row is an untrained model. Output: results/<run.name>_cloudfill.{md,json}
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config
from ocean_da.data.dataset import OceanData
from ocean_da.evaluation.cloudfill import compare_cloudfill, save
from ocean_da.utils import get_device, say, seed_all
from run import load_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. eval.n_seq=8")
    ap.add_argument("--methods", nargs="+", default=["spatiotemporal", "dineof", "dincae", "lklg"])
    ap.add_argument("--dineof-k", type=int, default=10)
    ap.add_argument("--dincae-steps", type=int, default=2000)
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    seed_all(cfg.run.seed)
    dev = get_device(cfg.run.device)
    say(f"device: {dev}")
    data = OceanData(cfg.data.path, dev)
    model = load_best(cfg, data, dev) if "lklg" in a.methods else None
    res = compare_cloudfill(cfg, data, model, tuple(a.methods), dineof_k=a.dineof_k,
                            dincae_steps=a.dincae_steps)
    say("\n" + save(cfg, res, a.methods))


if __name__ == "__main__":
    main()
