"""Run LKLG latent-dimension or gain-rank capacity ablations."""
import argparse
import os
import subprocess
import sys


DEFAULT_R = [16, 32, 64, 128]
DEFAULT_RANK = [1, 4, 8, 16, 32]
DEFAULT_SEEDS = [0]
DEFAULT_CONFIG = "configs/lklg_medium.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("latent", "rank"), default="latent")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--r", nargs="+", type=int, default=DEFAULT_R)
    parser.add_argument("--rank", nargs="+", type=int, default=DEFAULT_RANK)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--name-prefix", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sweep_values = args.r if args.study == "latent" else args.rank
    if any(value <= 0 for value in sweep_values):
        parser.error("swept dimensions and ranks must be positive")
    for value in sweep_values:
        for seed in args.seeds:
            if args.study == "latent":
                name = f"{args.name_prefix}latent_r{value}_s{seed}"
                swept_override = f"model.r={value}"
            else:
                name = f"{args.name_prefix}rank_k{value}_s{seed}"
                swept_override = f"model.rank_gain={value}"
                eval_path = os.path.join("results", f"{name}_eval.json")
                if os.path.exists(eval_path):
                    print(f"-- skipping {name}: {eval_path} already exists", flush=True)
                    continue
            cmd = [
                sys.executable, "run.py",
                "--config", args.config, "--stage", "all",
                "--set", swept_override,
                f"model.encoder=cnn",
                f"model.use_quantum=false",
                f"model.use_refiner=true",
                f"model.use_bloom=true",
                f"model.use_gain=true",
                f"run.name={name}",
                f"run.seed={seed}",
                f"train.seed={seed}",
            ]
            print(">>", " ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
