"""
tables.py -- turn result dictionaries into readable markdown / csv tables for the paper and README.
"""
import csv
import os


def scores_table(scores: dict, key="rmse") -> str:
    gaps = list(scores.keys())
    methods = list(scores[gaps[0]].keys())
    lines = ["| method | " + " | ".join(f"gap {g:.0%}" for g in gaps) + " |",
             "|---|" + "---|" * len(gaps)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{scores[g][m].get(key, float('nan')):.4f}" for g in gaps) + " |")
    return "\n".join(lines)


def scaling_table(rows: list) -> str:
    hdr = "| grid | N | explicit-B MB | localised MB | LKLG-gain MB | ms explicit | ms localised | ms LKLG step |"
    lines = [hdr, "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['grid']} | {r['N']} | {r['bytes_explicit_B']/2**20:.2f} | {r['bytes_localised']/2**20:.2f} | "
                     f"{r['bytes_lklg_gain']/2**20:.4f} | {r['ms_enoi_explicit']:.1f} | {r['ms_enoi_localised']:.1f} | {r['ms_lklg_step']:.1f} |")
    return "\n".join(lines)


def cost_table(cost: dict) -> str:
    lines = ["| method | params | ms / field | peak MB |", "|---|---|---|---|"]
    for k, v in cost.items():
        pm = "n/a" if v["peak_mb"] is None else f"{v['peak_mb']:.0f}"
        lines.append(f"| {k} | {v['params']} | {v['ms_field']:.2f} | {pm} |")
    return "\n".join(lines)


def write_csv(rows: list, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
