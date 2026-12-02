"""Compare cloud-removal methods on identical masks/noise.

    python scripts/compare_cloud_removal.py --npz data/processed/dataset.npz --truth-key <key> \
        --gaps 0.1 0.3 0.5 0.8 --methods dineof dincae spatiotemporal lklg

Protocol (OSSE): truth -> + noise -> cloud mask at each gap rate -> each method fills ->
RMSE / bias / correlation on the CLOUDED ocean pixels only (pixels the method never saw).

!! ADAPT THESE TWO PLACES to your repo (they are the only parts that depend on code I haven't seen):
   1. load_truth()  - which array in dataset.npz is the (T,H,W) truth and the (H,W) ocean mask
   2. run_lklg()    - how to call your trained LKLG on (obs, mask) and get the analysis (T,H,W)
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocean_da.baselines._smooth import gaussian_filter
from ocean_da.baselines.gapfill_classic import dineof, spatiotemporal_fill


def load_truth(path, key, ocean_key=None):
    d = np.load(path)
    truth = d[key].astype(np.float32)                       # expected (T,H,W), normalised
    ocean = d[ocean_key].astype(bool) if ocean_key else np.isfinite(truth).all(0)
    return np.nan_to_num(truth), ocean


def toy_truth(T=200, H=32, W=32, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    f = np.stack([np.sin(2*np.pi*(x/16 - t/20)) + .5*np.cos(2*np.pi*(y/24 + t/35)) for t in range(T)])
    f += gaussian_filter(rng.standard_normal(f.shape), (2, 2, 2)) * 2
    return f.astype(np.float32), np.ones((H, W), bool)


def cloud_mask(shape, gap, ocean, seed):
    rng = np.random.default_rng(seed)
    n = gaussian_filter(rng.standard_normal(shape), (1.5, 3, 3))
    n = (n - n.mean()) / n.std()
    cloud = n > np.quantile(n, 1 - gap)
    return (~cloud) & ocean[None]                           # True = observed


def run_lklg(obs, mask, ocean):
    """TODO: return LKLG analysis (T,H,W) for these observations.
    Simplest route: export from your evaluate stage with the same masks, e.g.
        np.save('results/lklg_analysis_gap{gap}.npy', analysis)
    and load it here. Or import your model and call run_cycle(...) directly."""
    raise NotImplementedError("wire up LKLG here (see docstring)")


def score(fill, truth, mask, ocean):
    m = (~mask) & ocean[None]                               # clouded ocean pixels
    e = (fill - truth)[m]
    c = np.corrcoef(fill[m], truth[m])[0, 1]
    return dict(rmse=float(np.sqrt(np.mean(e**2))), bias=float(e.mean()), corr=float(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz"); ap.add_argument("--truth-key", default="chl")
    ap.add_argument("--ocean-key", default=None)
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.8])
    ap.add_argument("--methods", nargs="+", default=["dineof", "dincae", "spatiotemporal"])
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dineof-k", type=int, default=None, help="fix the number of EOFs (skips slow cross-validation)")
    ap.add_argument("--dineof-kmax", type=int, default=15)
    ap.add_argument("--dineof-iter", type=int, default=200)
    ap.add_argument("--dincae-steps", type=int, default=3000)
    ap.add_argument("--out", default="results/cloudfill_compare")
    a = ap.parse_args()

    truth, ocean = load_truth(a.npz, a.truth_key, a.ocean_key) if a.npz else toy_truth()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows = []
    for gap in a.gaps:
        for seed in a.seeds:
            rng = np.random.default_rng(1000 + seed)
            obs = truth + a.noise * rng.standard_normal(truth.shape).astype(np.float32)
            mask = cloud_mask(truth.shape, gap, ocean, seed)
            for name in a.methods:
                t0 = time.time()
                if name == "dineof":
                    print("  running DINEOF ... (slow; use --dineof-k 6 for a fast run)", flush=True)
                    fill = dineof(obs, mask, ocean, k=a.dineof_k, k_max=a.dineof_kmax, max_iter=a.dineof_iter)
                elif name == "spatiotemporal":
                    fill = spatiotemporal_fill(obs, mask)
                elif name == "dincae":
                    import torch
                    from ocean_da.baselines.dincae import DINCAE, fit, predict
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    torch.manual_seed(seed)
                    mdl = DINCAE().to(dev)
                    fit(mdl, obs, mask, ocean, steps=a.dincae_steps, device=dev)
                    fill, _ = predict(mdl, obs, mask, ocean, device=dev)
                elif name == "lklg":
                    fill = run_lklg(obs, mask, ocean)
                else:
                    raise ValueError(name)
                r = dict(gap=gap, seed=seed, method=name, secs=round(time.time() - t0, 1),
                         **score(fill, truth, mask, ocean))
                rows.append(r); print(r, flush=True)

    json.dump(rows, open(a.out + ".json", "w"), indent=1)
    # markdown table: mean rmse over seeds
    methods = a.methods
    lines = ["| method | " + " | ".join(f"gap {int(g*100)}%" for g in a.gaps) + " |",
             "|---|" + "---|" * len(a.gaps)]
    for m in methods:
        cells = []
        for g in a.gaps:
            v = [r["rmse"] for r in rows if r["method"] == m and r["gap"] == g]
            cells.append(f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else ""))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
