"""
compare_runs.py -- put two finished runs side by side (results/<name>_eval.json).

  python scripts/compare_runs.py real real_excel            # NetCDF-built data vs Excel-built data
  python scripts/compare_runs.py real real_excel --method lklg persistence enoi_lklg

Writes results/compare_<a>_vs_<b>.md as well.
"""
import argparse
import json
import os

METRICS = [("rmse", "RMSE (lower is better)"), ("acc", "ACC"), ("coverage", "Coverage 1σ"), ("f1", "Bloom F1")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--method", nargs="*", default=["lklg"])
    ap.add_argument("--out_dir", default="results")
    x = ap.parse_args()
    A, B = (json.load(open(os.path.join(x.out_dir, f"{n}_eval.json")))["scores"] for n in (x.a, x.b))
    fmt = lambda v: "-" if v is None or v != v else f"{v:.4f}"
    md = []
    for m in x.method:
        for key, title in METRICS:
            md += [f"## {m}: {title}\n", f"| cloud cover | {x.a} | {x.b} | difference ({x.b} - {x.a}) |", "|---|---|---|---|"]
            for g in sorted(A, key=float):
                if g in B and m in A[g] and m in B[g]:
                    va, vb = A[g][m].get(key), B[g][m].get(key)
                    d = None if va is None or vb is None else vb - va
                    md.append(f"| {int(round(float(g) * 100))}% | {fmt(va)} | {fmt(vb)} | {fmt(d)} |")
            md.append("")
    text = "\n".join(md)
    open(os.path.join(x.out_dir, f"compare_{x.a}_vs_{x.b}.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
