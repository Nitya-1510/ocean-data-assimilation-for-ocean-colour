"""
build_dataset_from_excel.py -- read the Excel workbook and build the .npz that run.py trains on.

  python scripts/build_dataset_from_excel.py --xlsx data/excel/real_dataset.xlsx --out data/processed/real_excel_dataset.npz
  python scripts/build_dataset_from_excel.py --xlsx ... --out ... --check data/processed/real_dataset.npz   # compare with the original

Reading a large workbook takes a few minutes (Excel is a slow format). --check prints the largest difference for
every array, which should be 0 (or ~1e-7) when the workbook came from export_to_excel.py.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocean_da.data.excel_io import clean, read_excel  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="data/excel/real_dataset.xlsx")
    ap.add_argument("--out", default="data/processed/real_excel_dataset.npz")
    ap.add_argument("--check", default=None, help="an existing .npz to compare against")
    a = ap.parse_args()
    t0 = time.time()
    d, blanks = clean(read_excel(a.xlsx))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **d)
    print(f"read {a.xlsx} in {time.time() - t0:.0f} s -> {a.out}")
    print({k: v.shape for k, v in d.items()}, "| blank cells replaced by 0:", blanks or "none")
    if a.check:
        ref = np.load(a.check)
        for k in d:
            if k in ref.files:
                n = min(len(d[k]), len(ref[k])) if d[k].ndim and k not in ("ocean", "split") else None
                x, y = (d[k][:n], ref[k][:n]) if n else (d[k], ref[k])
                print(f"  {k:9s} max |difference| = {float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()):.3g}")
