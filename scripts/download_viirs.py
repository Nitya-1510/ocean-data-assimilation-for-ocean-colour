"""
download_viirs.py -- NOAA CoastWatch VIIRS daily chlorophyll-a (the REAL satellite observations, with clouds).

ERDDAP dataset `nesdisVHNSQchlaDaily` (science quality, 4 km, 2012-present) on coastwatch.pfeg.noaa.gov.
Variable `chlor_a`, dimensions [time][altitude][latitude][longitude], latitude runs north -> south.
No login needed.

A whole year at 4 km over the Bay of Bengal is a large request that can time out, so this script
requests ONE MONTH at a time, skips months that are already saved, and retries a failed month.
Run: python scripts/download_viirs.py --start 2022-06 --end 2026-04
UNTESTED end to end from the authoring sandbox; paste any error text it prints.
"""
import argparse
import calendar
import os
import time

import requests

BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisVHNSQchlaDaily.nc"
LAT, LON = (23.0, 5.0), (80.0, 98.0)          # (north, south), (west, east)


def months(start, end):
    y, m = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    while (y, m) <= (y1, m1):
        yield y, m
        m += 1
        if m > 12:
            y, m = y + 1, 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-06", help="first month, YYYY-MM")
    ap.add_argument("--end", default="2026-04", help="last month, YYYY-MM")
    ap.add_argument("--out", default="data/raw/viirs")
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for y, m in months(a.start, a.end):
        last = calendar.monthrange(y, m)[1]
        t0, t1 = f"{y}-{m:02d}-01T12:00:00Z", f"{y}-{m:02d}-{last:02d}T12:00:00Z"
        q = f"?chlor_a[({t0}):1:({t1})][(0.0):1:(0.0)][({LAT[0]}):1:({LAT[1]})][({LON[0]}):1:({LON[1]})]"
        path = os.path.join(a.out, f"viirs_{y}-{m:02d}.nc")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print("have", path)
            continue
        for attempt in range(1, a.retries + 1):
            print(f"requesting {y}-{m:02d} (attempt {attempt})", flush=True)
            try:
                r = requests.get(BASE + q, timeout=600)
            except requests.RequestException as e:
                print("  error", e)
                time.sleep(5)
                continue
            if r.status_code == 200:
                open(path, "wb").write(r.content)
                print("  saved", path, f"{len(r.content) / 1e6:.1f} MB")
                break
            print("  failed", r.status_code, r.text[:200].replace("\n", " "))
            if r.status_code in (400, 404):      # bad request or no data for this month: retrying will not help
                break
            time.sleep(5)
