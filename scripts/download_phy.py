"""
download_phy.py -- Copernicus Marine PHYSICS (the DRIVERS): GLOBAL_ANALYSISFORECAST_PHY_001_024.

The product is split into several daily datasets (checked with cm.open_dataset), so we download
each variable from the dataset that actually holds it, keep the surface layer, and merge everything
into ONE file, data/raw/phy/phy_bob.nc, which build_dataset.py reads:

    thetao  <- cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m
    so      <- cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m
    uo, vo  <- cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m
    zos     <- cmems_mod_glo_phy_anfc_0.083deg_P1D-m      (2D dataset: no depth axis)

All four start on 2022-06-01 (version 202406), so that is the earliest usable day.
Setup: pip install copernicusmarine netCDF4 xarray ; copernicusmarine login
Run:   python scripts/download_phy.py --start 2022-06-01 --end 2026-04-15
UNTESTED end to end from the authoring sandbox (no network there): paste any traceback.
"""
import argparse
import os

import copernicusmarine as cm
import numpy as np
import xarray as xr

SOURCES = [   # (dataset id, variables, has depth axis)
    ("cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m", ["thetao"], True),
    ("cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m", ["so"], True),
    ("cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m", ["uo", "vo"], True),
    ("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["zos"], False),
]
BOX = dict(minimum_longitude=80.0, maximum_longitude=98.0, minimum_latitude=5.0, maximum_latitude=23.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-06-01")      # first day available in the physics datasets
    ap.add_argument("--end", default="2026-04-15")        # last day of the BGC chlorophyll dataset (check yours)
    ap.add_argument("--out", default="data/raw/phy")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    parts = []
    for i, (ds_id, variables, has_depth) in enumerate(SOURCES):
        fname = f"_part{i}.nc"
        fpath = os.path.join(a.out, fname)
        if os.path.exists(fpath):
            os.remove(fpath)
        extra = dict(minimum_depth=0.0, maximum_depth=1.0) if has_depth else {}   # surface layer only
        print(f"[{i + 1}/{len(SOURCES)}] {ds_id}  {variables}", flush=True)
        cm.subset(dataset_id=ds_id, variables=variables, start_datetime=a.start, end_datetime=a.end,
                  output_directory=a.out, output_filename=fname, **extra, **BOX)
        d = xr.open_dataset(fpath)
        if "depth" in d.dims:
            d = d.isel(depth=0, drop=True)
        parts.append(d.load())
        d.close()
        os.remove(fpath)

    base = parts[0]
    aligned = [base]
    for d in parts[1:]:                     # make the grids identical even if float rounding differs
        aligned.append(d.reindex(latitude=base.latitude, longitude=base.longitude,
                                 method="nearest", tolerance=0.01))
    merged = xr.merge(aligned, join="inner")
    outp = os.path.join(a.out, "phy_bob.nc")
    merged.to_netcdf(outp)
    print("saved", outp, "| variables", list(merged.data_vars), "| days", merged.sizes.get("time"))
