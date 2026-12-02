"""Run the LKLG latent-dimension capacity ablation."""
import argparse
import os
import subprocess


DEFAULT_R = [16, 32, 64, 128]
DEFAULT_SEEDS = [0]
DEFAULT_CONFIG = "configs/lklg_medium.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--r", nargs="+", type=int, default=DEFAULT_R)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--name-prefix", default="latent")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for r in args.r:
        if r <= 0:
            parser.error("every latent dimension must be positive")
    for r in args.r:
        for seed in args.seeds:
            name = f"{args.name_prefix}_r{r}_s{seed}"
            cmd = [
                os.path.join(".venv", "Scripts", "python.exe"), "run.py",
                "--config", args.config, "--stage", "all",
                "--set", f"model.r={r}",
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
