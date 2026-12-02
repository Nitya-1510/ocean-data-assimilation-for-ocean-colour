"""Presentation figure comparing encoder variants inside LKLG.

Run from the project root with:
    python results/encoder_comparison.py
The PNG is written beside this script at 300 dpi.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ENCODERS = {
    "ViT": {"rmse": (0.3767, 0.4027), "coverage": (0.7017, 0.6702), "params": 431_213, "ms": 14.87},
    "CNN": {"rmse": (0.4110, 0.4326), "coverage": (0.7639, 0.7344), "params": 565_533, "ms": 14.11},
    "ResNet": {"rmse": (0.4323, 0.4524), "coverage": (0.6486, 0.6270), "params": 621_597, "ms": 15.54},
    "FNO": {"rmse": (0.5226, 0.5306), "coverage": (0.6533, 0.6531), "params": 950_413, "ms": 20.88},
}
BASELINES = {
    "Persistence": (0.1755, 0.3418),
    "Linear KF": (0.1869, 0.2304),
    "EnOI": (0.1371, 0.2609),
}

# Order every encoder panel by mean RMSE across the two observation-gap settings.
order = sorted(ENCODERS, key=lambda name: np.mean(ENCODERS[name]["rmse"]))
colors = dict(zip(order, plt.get_cmap("tab10").colors[: len(order)]))
x = np.arange(len(order))

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.titlesize": 16,
})

fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
fig.suptitle("Encoder comparison inside LKLG (single seed, short config)", fontweight="bold")

# 1. RMSE grouped bars and baseline reference lines.
ax = axs[0, 0]
width = 0.36
rmse30 = [ENCODERS                                                                  [name]["rmse"][0] for name in order]
rmse70 = [ENCODERS[name]["rmse"][1] for name in order]
ax.bar(x - width / 2, rmse30, width, label="Gap 30%", color=[colors[n] for n in order], alpha=0.72)
ax.bar(x + width / 2, rmse70, width, label="Gap 70%", color=[colors[n] for n in order], alpha=1.0)
baseline_colors = {"Persistence": "#444444", "Linear KF": "#777777", "EnOI": "#aaaaaa"}
for method, vals in BASELINES.items():
    ax.axhline(vals[0], color=baseline_colors[method], linestyle="--", linewidth=1.2)
    ax.axhline(vals[1], color=baseline_colors[method], linestyle=":", linewidth=1.5)
ax.set_title("RMSE and baseline references")
ax.set_ylabel("RMSE (normalized units)")
ax.set_xticks(x, order)
ax.set_ylim(0, 0.60)
ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
ax.set_axisbelow(True)
bar_legend = ax.legend(loc="upper left", title="Encoder bars", frameon=False)
ax.add_artist(bar_legend)
baseline_handles = [
    Line2D([0], [0], color=baseline_colors[n], lw=1.4, linestyle="--", label=f"{n} (gap 30%)")
    for n in BASELINES
] + [
    Line2D([0], [0], color=baseline_colors[n], lw=1.4, linestyle=":", label=f"{n} (gap 70%)")
    for n in BASELINES
]
ax.legend(handles=baseline_handles, loc="upper right", ncol=2, frameon=False, title="Dashed: gap 30%   Dotted: gap 70%")

# 2. Parameter counts.
ax = axs[0, 1]
params_k = [ENCODERS[name]["params"] / 1000 for name in order]
bars = ax.bar(x, params_k, color=[colors[n] for n in order], width=0.68)
ax.bar_label(bars, labels=[f"{v:.0f}k" for v in params_k], padding=3, fontsize=9)
ax.set_title("Model size")
ax.set_ylabel("Parameters (thousands)")
ax.set_xticks(x, order)
ax.set_ylim(0, 1100)
ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
ax.set_axisbelow(True)

# 3. Runtime.
ax = axs[1, 0]
times = [ENCODERS[name]["ms"] for name in order]
bars = ax.bar(x, times, color=[colors[n] for n in order], width=0.68)
ax.bar_label(bars, labels=[f"{v:.2f}" for v in times], padding=3, fontsize=9)
ax.set_title("Inference cost")
ax.set_ylabel("Milliseconds per field (ms/field)")
ax.set_xticks(x, order)
ax.set_ylim(0, 25)
ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
ax.set_axisbelow(True)

# 4. One-sigma coverage.
ax = axs[1, 1]
cov30 = [ENCODERS[name]["coverage"][0] for name in order]
cov70 = [ENCODERS[name]["coverage"][1] for name in order]
ax.bar(x - width / 2, cov30, width, label="Gap 30%", color=[colors[n] for n in order], alpha=0.72)
ax.bar(x + width / 2, cov70, width, label="Gap 70%", color=[colors[n] for n in order], alpha=1.0)
ax.axhline(0.68, color="#333333", linestyle="--", linewidth=1.3, label="Ideal (0.68)")
ax.set_title("Uncertainty calibration")
ax.set_ylabel("Coverage (fraction within 1σ)")
ax.set_xticks(x, order)
ax.set_ylim(0.55, 0.82)
ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")

fig.text(0.5, -0.015, "Preliminary comparison: one seed and short configuration. Lower RMSE is better.",
         ha="center", va="bottom", fontsize=9, color="#444444")

output_path = Path(__file__).with_name("encoder_comparison.png")
fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
print("Encoder comparison (sorted by average RMSE; lower is better)", flush=True)
print(f"{'Encoder':<10} {'RMSE 30%':>10} {'RMSE 70%':>10} {'Params':>10} {'ms/field':>10}", flush=True)
print("-" * 54, flush=True)
for name in order:
    values = ENCODERS[name]
    print(
        f"{name:<10} {values['rmse'][0]:>10.4f} {values['rmse'][1]:>10.4f} "
        f"{values['params']:>10,} {values['ms']:>10.2f}",
        flush=True,
    )
print(f"\nSaved figure: {output_path.resolve()} (300 dpi)", flush=True)
plt.show()
plt.close(fig)
