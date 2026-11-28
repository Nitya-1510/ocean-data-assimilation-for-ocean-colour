"""
download_viirs.py -- NOAA CoastWatch VIIRS daily chlorophyll-a (the REAL satellite observations, with clouds).

ERDDAP dataset `nesdisVHNSQchlaDaily` (4 km, 2012-present) on coastwatch.pfeg.noaa.gov. Variable `chlor_a`.
No login needed. ERDDAP URL syntax: variable[(time0):(time1)][(altitude)][(lat_hi):(lat_lo)][(lon_lo):(lon_hi)]
UNTESTED against the live server (the authoring sandbox had no access): if the request fails, open
https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisVHNSQchlaDaily.html and compare dimension order /
latitude direction. Use `--stride` to thin the days if the server limits request size; the script
downloads year by year to stay under limits.
"""
import argparse
import os

import requests

BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisVHNSQchlaDaily.nc"
LAT, LON = (23.0, 5.0), (80.0, 98.0)          # (north, south), (west, east)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start_year", type=int, default=2021)
    ap.add_argument("--end_year", type=int, default=2026)
    ap.add_argument("--out", default="data/raw/viirs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for y in range(a.start_year, a.end_year + 1):
        t0, t1 = f"{y}-01-01T12:00:00Z", f"{y}-12-31T12:00:00Z"
        q = f"?chlor_a[({t0}):1:({t1})][(0.0):1:(0.0)][({LAT[0]}):1:({LAT[1]})][({LON[0]}):1:({LON[1]})]"
        path = os.path.join(a.out, f"viirs_{y}.nc")
        print("requesting", y)
        r = requests.get(BASE + q, timeout=600)
        if r.status_code != 200:
            print("  failed", r.status_code, r.text[:200])
            continue
        open(path, "wb").write(r.content)
        print("  saved", path)
