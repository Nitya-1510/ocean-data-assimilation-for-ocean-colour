"""
view_dataset.py -- look at a dataset .npz: a summary table in the terminal and a picture of one day.

  python scripts/view_dataset.py                                   # data/processed/real_dataset.npz, a day in the middle
  python scripts/view_dataset.py --path data/processed/dataset.npz --day 100
  python scripts/view_dataset.py --day 700 --out day700.png

The picture shows the truth chlorophyll map, every physics driver, and what the satellite saw (grey = hidden by cloud).
Values are NORMALISED (0 = the training-period average, +1 = one standard deviation above it).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REAL_DRIVERS = ["Temperature", "Salinity", "Sea height", "Current east (u)", "Current north (v)"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/processed/real_dataset.npz")
    ap.add_argument("--day", type=int, default=None)
    ap.add_argument("--out", default="dataset_view.png")
    a = ap.parse_args()

    z = np.load(a.path)
    chl, drv, ocean = z["chl"], z["drivers"], z["ocean"] > 0
    T, H, W = chl.shape
    C = drv.shape[1]
    split = z["split"].tolist()
    names = REAL_DRIVERS if C == 5 else [f"Driver {i + 1}" for i in range(C)]
    has_obs = "obs_chl" in z.files
    day = T // 2 if a.day is None else min(max(a.day, 0), T - 1)

    print(f"file      : {a.path}")
    print(f"arrays    : {z.files}")
    print(f"days      : {T}    grid: {H} x {W}    drivers: {C}    ocean pixels: {int(ocean.sum())} of {H * W}")
    print(f"split     : train days {split[0]}-{split[1]}, val {split[2]}-{split[3]}, test {split[4]}-{split[5]}")
    if "dates" in z.files:
        d = z["dates"]
        print(f"dates     : {d[0]} to {d[-1]}")
    if has_obs:
        print(f"satellite : {z['obs_mask'][:, ocean].mean():.1%} of ocean pixels seen on average; "
              f"{int((z['obs_mask'].reshape(T, -1).sum(1) > 0).sum())} days have any satellite pixel")
    print(f"\nsummary over all days (ocean pixels only), normalised units:")
    print(f"{'variable':<20}{'min':>9}{'mean':>9}{'max':>9}{'std':>9}")
    rows = [("Chlorophyll (truth)", chl)] + [(names[c], drv[:, c]) for c in range(C)]
    for n, arr in rows:
        v = arr[:, ocean]
        print(f"{n:<20}{np.nanmin(v):>9.2f}{np.nanmean(v):>9.2f}{np.nanmax(v):>9.2f}{np.nanstd(v):>9.2f}")

    print(f"\nday {day}: 6 x 6 patch from the middle of the chlorophyll map (rows/cols {H // 2 - 3}-{H // 2 + 2}; land shows as 0)")
    with np.printoptions(precision=2, suppress=True):
        print(chl[day, H // 2 - 3:H // 2 + 3, W // 2 - 3:W // 2 + 3])

    panels = [("Chlorophyll (truth)", chl[day], "viridis")] + [(names[c], drv[day, c], "coolwarm") for c in range(C)]
    if has_obs:
        o = np.where(z["obs_mask"][day] > 0, z["obs_chl"][day], np.nan)
        panels.append(("Satellite (grey = cloud)", o, "viridis"))
    cols = 4
    rws = int(np.ceil(len(panels) / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(4.2 * cols, 4 * rws))
    axs = np.atleast_1d(axs).ravel()
    for ax, (t, f, cm) in zip(axs, panels):
        f = np.where(ocean, f, np.nan)
        cmap = plt.get_cmap(cm).copy()
        cmap.set_bad("#bbbbbb" if "Satellite" in t else "#222222")
        im = ax.imshow(f, origin="lower", cmap=cmap)
        ax.set_title(t, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)
    for ax in axs[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"{os.path.basename(a.path)} · day {day} of {T} · normalised values", fontsize=13)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"\nsaved {a.out}")