"""
download_bgc.py -- Copernicus Marine BIOGEOCHEMISTRY (the model-world chlorophyll):
GLOBAL_ANALYSISFORECAST_BGC_001_028, dataset `cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m` (starts 2021-11-01).
Variable `chl` = total chlorophyll-a. In OSSE mode this plays the role of the TRUTH.
Run: python scripts/download_bgc.py --start 2021-11-01 --end 2026-06-30   (needs `copernicusmarine login`)
UNTESTED against the live server; check ids with `copernicusmarine describe --contains bgc-pft`.
"""
import argparse

import copernicusmarine as cm

DATASET = "cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m"
BOX = dict(minimum_longitude=80.0, maximum_longitude=98.0, minimum_latitude=5.0, maximum_latitude=23.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-11-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--out", default="data/raw/bgc")
    a = ap.parse_args()
    cm.subset(dataset_id=DATASET, variables=["chl"], start_datetime=a.start, end_datetime=a.end,
              minimum_depth=0.0, maximum_depth=1.0, output_directory=a.out,
              output_filename="bgc_bob.nc", overwrite=True, **BOX)
    print("saved", a.out)
