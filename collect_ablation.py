"""Collect LKLG latent-dimension or gain-rank evaluation results."""
import argparse
import glob
import json
import os
import re


RUN_PATTERNS = {
    "latent": re.compile(r"(?:smoke_)?latent_r(?P<value>\d+)_s(?P<seed>\d+)_eval\.json$"),
    "rank": re.compile(r"(?:smoke_)?rank_k(?P<value>\d+)_s(?P<seed>\d+)_eval\.json$"),
}
DEFAULT_RANK_LATENT_DIM = 64
SCORE_KEYS = ("rmse", "rmse_bg", "bias", "acc", "coverage")
CALIBRATION_KEYS = ("cov_1sigma", "cov_2sigma")
COST_KEYS = ("params", "ms_field", "peak_mb")


def collect(results_dir, study="latent"):
    rows = []
    pattern = "latent_r*_s*_eval.json" if study == "latent" else "*rank_k*_s*_eval.json"
    for path in sorted(glob.glob(os.path.join(results_dir, pattern))):
        match = RUN_PATTERNS[study].search(os.path.basename(path))
        if match is None:
            continue
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        swept_value, seed = int(match.group("value")), int(match.group("seed"))
        r = swept_value if study == "latent" else DEFAULT_RANK_LATENT_DIM
        scores = report.get("scores", {})
        calib = report.get("calibration", {}).get("lklg")
        cost = report.get("cost", {}).get("lklg", {})
        scores_by_gap = {
            gap: {key: methods.get("lklg", {}).get(key) for key in SCORE_KEYS}
            for gap, methods in scores.items()
        }
        row = {
            "run": os.path.basename(path)[:-len("_eval.json")],
            "seed": seed,
            "scores": scores_by_gap,
            "calibration": ({key: calib.get(key) for key in CALIBRATION_KEYS}
                            if calib is not None else None),
            "cost": {key: cost.get(key) for key in COST_KEYS},
            "latent_state_memory_bytes": r * 4,
        }
        if study == "latent":
            row["r"] = swept_value
        else:
            row["gain_rank"] = swept_value
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("latent", "rank"), default="latent")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    rows = collect(args.results_dir, args.study)
    default_output = "latent_dim_ablation.json" if args.study == "latent" else "gain_rank_ablation.json"
    output = args.output or os.path.join(args.results_dir, default_output)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump({"runs": rows}, f, indent=2)
    print(f"Wrote {len(rows)} run summaries to {output}")


if __name__ == "__main__":
    main()
