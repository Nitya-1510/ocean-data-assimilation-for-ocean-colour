"""
download_phy.py -- Copernicus Marine PHYSICS (the DRIVERS): GLOBAL_ANALYSISFORECAST_PHY_001_024.

Daily-mean 1/12 degree product `cmems_mod_glo_phy_anfc_0.083deg_P1D-m`. We take thetao (temperature),
so (salinity), zos (sea-surface height), uo, vo (currents) at the surface over the Bay of Bengal.

One-time setup:  pip install copernicusmarine ;  copernicusmarine login
Run:             python scripts/download_phy.py --start 2021-11-01 --end 2026-06-30
UNTESTED against the live server from the authoring sandbox (no network there): if a dataset id or
variable name has changed, run `copernicusmarine describe --contains phy_anfc` and edit the constants.
"""
import argparse

import copernicusmarine as cm

DATASET = "cmems_mod_glo_phy_anfc_0.083deg_P1D-m"
VARS = ["thetao", "so", "zos", "uo", "vo"]
BOX = dict(minimum_longitude=80.0, maximum_longitude=98.0, minimum_latitude=5.0, maximum_latitude=23.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-11-01")      # chosen to match the BGC dataset start
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--out", default="data/raw/phy")
    a = ap.parse_args()
    cm.subset(dataset_id=DATASET, variables=VARS, start_datetime=a.start, end_datetime=a.end,
              minimum_depth=0.0, maximum_depth=1.0,       # surface layer only
              output_directory=a.out, output_filename="phy_bob.nc", **BOX)
    print("saved", a.out)
