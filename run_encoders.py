import argparse
import json
import os
import subprocess
import sys

ENCODERS = ["cnn", "resnet", "vit", "fno"]
SEEDS = [0]                                  # start with one seed; use [0, 1, 2] later
CONFIG = "configs/lklg_quick.yaml"           # switch to lklg_medium.yaml once this works
OUT_DIR = "results"


def print_summary():
    """Print the trained LKLG RMSE for each encoder, using its saved evaluation."""
    print("\nEncoder comparison (LKLG RMSE; lower is better)", flush=True)
    print(f"{'encoder':<10} {'gap 30%':>10} {'gap 70%':>10}", flush=True)
    print("-" * 32, flush=True)
    for enc in ENCODERS:
        path = os.path.join(OUT_DIR, f"enc_{enc}_s0_eval.json")
        if not os.path.exists(path):
            print(f"{enc:<10} {'missing evaluation: ' + path}", flush=True)
            continue
        with open(path, encoding="utf-8") as f:
            scores = json.load(f)["scores"]
        rmse30 = scores["0.3"]["lklg"]["rmse"]
        rmse70 = scores["0.7"]["lklg"]["rmse"]
        print(f"{enc:<10} {rmse30:>10.4f} {rmse70:>10.4f}", flush=True)
    print(f"Full per-encoder reports: {OUT_DIR}/enc_<encoder>_s0_eval.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run and compare the four encoder variants.")
    parser.add_argument("--summary-only", action="store_true", help="print saved results without rerunning training")
    args = parser.parse_args()

    if not args.summary_only:
        for enc in ENCODERS:
            for seed in SEEDS:
                cmd = [
                    sys.executable, "run.py", "--config", CONFIG, "--stage", "all",
                    "--set", f"model.encoder={enc}",
                    f"run.name=enc_{enc}_s{seed}",
                    f"run.seed={seed}",
                    f"train.seed={seed}",
                ]
                print(">>", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)

    print_summary()
