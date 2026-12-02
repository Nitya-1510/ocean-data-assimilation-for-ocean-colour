"""Collect latent-dimension LKLG evaluation results into a JSON summary."""
import argparse
import glob
import json
import os
import re


RUN_PATTERN = re.compile(r"latent_r(?P<r>\d+)_s(?P<seed>\d+)_eval\.json$")
SCORE_KEYS = ("rmse", "rmse_bg", "bias", "acc", "coverage")
CALIBRATION_KEYS = ("cov_1sigma", "cov_2sigma")
COST_KEYS = ("params", "ms_field", "peak_mb")


def collect(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "latent_r*_s*_eval.json"))):
        match = RUN_PATTERN.search(os.path.basename(path))
        if match is None:
            continue
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        r, seed = int(match.group("r")), int(match.group("seed"))
        scores = report.get("scores", {})
        calib = report.get("calibration", {}).get("lklg")
        cost = report.get("cost", {}).get("lklg", {})
        scores_by_gap = {
            gap: {key: methods.get("lklg", {}).get(key) for key in SCORE_KEYS}
            for gap, methods in scores.items()
        }
        rows.append({
            "run": os.path.basename(path)[:-len("_eval.json")],
            "r": r,
            "seed": seed,
            "scores": scores_by_gap,
            "calibration": ({key: calib.get(key) for key in CALIBRATION_KEYS}
                            if calib is not None else None),
            "cost": {key: cost.get(key) for key in COST_KEYS},
            "latent_state_memory_bytes": r * 4,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    rows = collect(args.results_dir)
    output = args.output or os.path.join(args.results_dir, "latent_dim_ablation.json")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump({"runs": rows}, f, indent=2)
    print(f"Wrote {len(rows)} run-gap rows to {output}")


if __name__ == "__main__":
    main()
