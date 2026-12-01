"""
build_dataset.py -- combine the raw downloads into data/processed/dataset.npz (the format run.py reads).

Steps
  1. open phy (drivers), bgc (model chlorophyll = OSSE truth), viirs (satellite chlorophyll)
  2. keep the days all three share; interpolate everything onto one H x W grid over the Bay of Bengal
  3. chlorophyll -> log10, then subtract the train-period mean / divide by std (normalised anomaly);
     drivers normalised per channel with train statistics (NO test information leaks into the stats)
  4. ocean mask = pixels where the BGC model has data; satellite mask = where VIIRS is finite
  5. chronological split 60 / 15 / 25 % with a gap between blocks
UNTESTED on real downloads from the authoring sandbox: check the printed shapes and the NaN fractions.
"""
import argparse
import glob
import os

import numpy as np
import xarray as xr


def norm_axes(ds):
    ren = {}
    for k in ds.coords:
        if k.lower() in ("lat", "latitude"):
            ren[k] = "lat"
        if k.lower() in ("lon", "longitude"):
            ren[k] = "lon"
    ds = ds.rename(ren)
    return ds.sortby("lat").sortby("lon")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/dataset.npz")
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--gap", type=int, default=7)
    a = ap.parse_args()

    phy = norm_axes(xr.open_dataset(os.path.join(a.raw, "phy", "phy_bob.nc")))
    bgc = norm_axes(xr.open_dataset(os.path.join(a.raw, "bgc", "bgc_bob.nc")))
    vi = norm_axes(xr.open_mfdataset(sorted(glob.glob(os.path.join(a.raw, "viirs", "*.nc")))))
    for d in (phy, bgc, vi):                     # drop depth/altitude singleton axes
        for ax in ("depth", "altitude"):
            if ax in d.dims:
                d = d.isel({ax: 0})
    phy = phy.isel(depth=0) if "depth" in phy.dims else phy
    bgc = bgc.isel(depth=0) if "depth" in bgc.dims else bgc
    vi = vi.isel(altitude=0) if "altitude" in vi.dims else vi

    lat = np.linspace(5.0, 23.0, a.H)
    lon = np.linspace(80.0, 98.0, a.W)
    # keep every day that physics AND the chlorophyll model share; VIIRS is patchy, so a day without a VIIRS image
    # is kept and treated as completely cloudy (no satellite pixels) instead of being thrown away
    days = np.intersect1d(phy.time.dt.floor("D").values, bgc.time.dt.floor("D").values)
    vdays = np.intersect1d(days, vi.time.dt.floor("D").values)
    print("days used:", len(days), days[0], "->", days[-1], "| of these with a VIIRS image:", len(vdays))

    def grid(ds, var):
        ds = ds.assign_coords(time=ds.time.dt.floor("D"))
        ds = ds.sel(time=~ds.get_index("time").duplicated()).reindex(time=days)   # missing days -> NaN
        return ds[var].interp(lat=lat, lon=lon).values.astype("float32")        # [T,H,W]

    chl = grid(bgc, "chl")
    ocean = np.isfinite(chl).all(0).astype("float32")                           # [H,W]
    sat = grid(vi, "chlor_a")
    drv = np.stack([grid(phy, v) for v in ("thetao", "so", "zos", "uo", "vo")], 1)   # [T,5,H,W]

    T = len(days)
    a0, a1 = int(0.60 * T), int(0.75 * T)
    split = np.array([0, a0 - a.gap, a0, a1 - a.gap, a1, T])        # train | gap | val | gap | test
    tr = slice(0, split[1])

    def lognorm(x):
        lx = np.log10(np.clip(x, 1e-3, None))
        mu, sd = np.nanmean(lx[tr][:, ocean > 0]), np.nanstd(lx[tr][:, ocean > 0])
        return (lx - mu) / sd, mu, sd

    chl_n, mu, sd = lognorm(chl)
    obs_mask = np.isfinite(sat).astype("float32") * ocean
    sat_n = np.where(obs_mask > 0, (np.log10(np.clip(np.nan_to_num(sat, nan=1.0), 1e-3, None)) - mu) / sd, 0.0)
    chl_n = np.nan_to_num(chl_n * ocean)
    dm = np.nanmean(drv[tr], axis=(0, 2, 3), keepdims=True)
    ds_ = np.nanstd(drv[tr], axis=(0, 2, 3), keepdims=True) + 1e-6
    drv = np.nan_to_num((drv - dm) / ds_)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, chl=chl_n.astype("float32"), drivers=drv.astype("float32"), ocean=ocean,
             obs_chl=sat_n.astype("float32"), obs_mask=obs_mask, split=split)
    print("saved", a.out, "| chl", chl_n.shape, "| drivers", drv.shape, "| satellite coverage",
          float(obs_mask[:, ocean > 0].mean()))
