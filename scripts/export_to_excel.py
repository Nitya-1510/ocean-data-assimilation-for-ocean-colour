"""
export_to_excel.py -- write the processed dataset (.npz) as an Excel workbook.

  python scripts/export_to_excel.py --npz data/processed/real_dataset.npz --out data/excel/real_dataset.xlsx
  python scripts/export_to_excel.py --npz data/processed/real_dataset.npz --out data/excel/small.xlsx --days 200   # quick test

A full real record is millions of cells: expect a large file and a few minutes. Use --days to try a short record first
(the train/val/test split in the file is NOT changed, so only use a shortened file to test the pipeline).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocean_da.data.excel_io import write_excel  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/processed/real_dataset.npz")
    ap.add_argument("--out", default="data/excel/real_dataset.xlsx")
    ap.add_argument("--days", type=int, default=None, help="export only the first N days (for a quick test)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    d = dict(np.load(a.npz))
    t0 = time.time()
    write_excel(d, a.out, a.days)
    print(f"wrote {a.out}  ({os.path.getsize(a.out) / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
