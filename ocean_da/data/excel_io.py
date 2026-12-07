"""
excel_io.py -- the processed dataset as an Excel workbook, and back.

Why: to test how the model behaves when its training data comes from a spreadsheet instead of NetCDF files.
The workbook holds exactly the arrays of the .npz file (same numbers, same normalisation), laid out as tables:

  sheet "meta"        key | value rows: T, H, W, C, split_0 .. split_5
  sheet "ocean"       H rows x W columns, 1 = ocean, 0 = land
  sheet "chl"         one row per day, one column per pixel (pixel = row * W + col); header "day", "p0", "p1", ...
  sheet "drivers_0" .. "drivers_{C-1}"   same layout, one sheet per driver channel
  sheet "obs_chl", "obs_mask"            optional, same layout (satellite values and visibility)

Excel limits: 1,048,576 rows and 16,384 columns per sheet, so a grid can be at most 127 x 127 (16,383 pixels: 1 column is the
day column) and a record at most ~1 million days. Blank cells are read back as NaN.
"""
import numpy as np

MAX_COLS = 16384
MAX_ROWS = 1048576


def _need(path):
    try:
        import openpyxl  # noqa: F401
        import xlsxwriter  # noqa: F401
    except ImportError as e:                                  # pragma: no cover
        raise SystemExit(f"{e}. Install with: pip install openpyxl xlsxwriter")


def write_excel(d: dict, path: str, days: int = None):
    """d: the arrays of the .npz (chl, drivers, ocean, split, optionally obs_chl, obs_mask)."""
    _need(path)
    import xlsxwriter
    chl, drv, ocean, split = d["chl"], d["drivers"], d["ocean"], np.asarray(d["split"]).tolist()
    T, H, W = chl.shape
    C = drv.shape[1]
    if days is not None:
        T = min(T, int(days))
    if H * W + 1 > MAX_COLS:
        raise ValueError(f"grid {H}x{W} has {H * W} pixels: an Excel sheet has at most {MAX_COLS - 1} data columns")
    if T + 1 > MAX_ROWS:
        raise ValueError(f"{T} days do not fit in one Excel sheet (limit {MAX_ROWS - 1})")
    wb = xlsxwriter.Workbook(path, {"constant_memory": True})

    ws = wb.add_worksheet("meta")
    rows = [("T", T), ("H", H), ("W", W), ("C", C)] + [(f"split_{i}", int(v)) for i, v in enumerate(split)]
    for i, (k, v) in enumerate(rows):
        ws.write_row(i, 0, [k, v])

    ws = wb.add_worksheet("ocean")
    for r in range(H):
        ws.write_row(r, 0, [float(v) for v in ocean[r]])

    def table(name, arr):                                     # arr [T,H,W]
        w = wb.add_worksheet(name)
        w.write_row(0, 0, ["day"] + [f"p{i}" for i in range(H * W)])
        flat = arr.reshape(arr.shape[0], -1)
        for t in range(T):
            w.write_row(t + 1, 0, [t] + [None if v != v else float(v) for v in flat[t]])

    table("chl", chl)
    for c in range(C):
        table(f"drivers_{c}", drv[:, c])
    if "obs_chl" in d:
        table("obs_chl", d["obs_chl"])
        table("obs_mask", d["obs_mask"])
    wb.close()


def read_excel(path: str) -> dict:
    """Workbook -> dict of arrays with the same keys and dtypes as the .npz."""
    _need(path)
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    meta = {str(r[0]): r[1] for r in wb["meta"].iter_rows(values_only=True) if r and r[0] is not None}
    T, H, W, C = (int(meta[k]) for k in ("T", "H", "W", "C"))
    split = np.array([int(meta[f"split_{i}"]) for i in range(6)], dtype=np.int64)

    ocean = np.zeros((H, W), np.float32)
    for r, row in enumerate(wb["ocean"].iter_rows(values_only=True)):
        if r < H:
            ocean[r] = [0.0 if v is None else v for v in row[:W]]

    def table(name):
        out = np.full((T, H * W), np.nan, np.float32)
        for t, row in enumerate(wb[name].iter_rows(min_row=2, values_only=True)):
            if t >= T:
                break
            out[t] = [np.nan if v is None else v for v in row[1:H * W + 1]]
        return out.reshape(T, H, W)

    d = {"chl": table("chl"),
         "drivers": np.stack([table(f"drivers_{c}") for c in range(C)], 1).astype(np.float32),
         "ocean": ocean, "split": split}
    if "obs_chl" in wb.sheetnames:
        d["obs_chl"], d["obs_mask"] = table("obs_chl"), table("obs_mask")
    wb.close()
    return d


def clean(d: dict) -> dict:
    """Replace blank cells (NaN) by 0 - land and missing satellite pixels are 0 in the .npz - and report how many."""
    n = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
            bad = int(np.isnan(v).sum())
            if bad:
                n[k] = bad
                d[k] = np.nan_to_num(v, nan=0.0)
    d["ocean"] = (d["ocean"] > 0.5).astype(np.float32)
    return d, n
