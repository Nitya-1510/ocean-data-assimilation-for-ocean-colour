"""
download_phy.py -- Copernicus Marine PHYSICS (the DRIVERS): GLOBAL_ANALYSISFORECAST_PHY_001_024, daily means, 1/12 degree.

In this product each variable group lives in its OWN dataset, so we download them one by one and merge them into
ONE file, data/raw/phy/phy_bob.nc, with the variables thetao, so, zos, uo, vo (what build_dataset.py expects).

  temperature  thetao   cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m   (3D -> we keep the surface layer)
  salinity     so       cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m      (3D -> surface layer)
  currents     uo, vo   cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m     (3D -> surface layer)
  sea height   zos      cmems_mod_glo_phy_anfc_0.083deg_P1D-m         (2D surface fields)

One-time setup:  pip install copernicusmarine xarray netcdf4 ;  copernicusmarine login
Run:             python scripts/download_phy.py --start 2023-01-01 --end 2023-03-31        (small test)
                 python scripts/download_phy.py                                           (everything)
"""
import argparse
import os

import copernicusmarine as cm
import xarray as xr

BOX = dict(minimum_longitude=80.0, maximum_longitude=98.0, minimum_latitude=5.0, maximum_latitude=23.0)
PARTS = [  # (dataset id, variables, is it 3D?)
    ("cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m", ["thetao"], True),
    ("cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m", ["so"], True),
    ("cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m", ["uo", "vo"], True),
    ("cmems_mod_glo_phy_anfc_0.083deg_P1D-m", ["zos"], False),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-11-01")      # chosen to match the BGC dataset start
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--out", default="data/raw/phy")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pieces = []
    for ds_id, vars_, is3d in PARTS:
        fn = f"part_{vars_[0]}.nc"
        extra = dict(minimum_depth=0.0, maximum_depth=1.0) if is3d else {}
        print(f"--- downloading {vars_} from {ds_id}")
        cm.subset(dataset_id=ds_id, variables=vars_, start_datetime=a.start, end_datetime=a.end,
                  output_directory=a.out, output_filename=fn, overwrite=True, **extra, **BOX)
        d = xr.open_dataset(os.path.join(a.out, fn))
        if "depth" in d.dims:
            d = d.isel(depth=0, drop=True)                 # surface layer only
        pieces.append(d)

    merged = xr.merge(pieces, join="inner")
    merged.to_netcdf(os.path.join(a.out, "phy_bob.nc"))
    print("saved", os.path.join(a.out, "phy_bob.nc"), "| variables:", list(merged.data_vars), "| days:", merged.sizes["time"])
