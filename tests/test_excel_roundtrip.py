import numpy as np
import pytest

from ocean_da.data.excel_io import clean, read_excel, write_excel


def _toy(T=12, H=5, W=6, C=2, seed=0):
    r = np.random.default_rng(seed)
    ocean = (r.random((H, W)) > 0.2).astype(np.float32)
    return {"chl": (r.normal(size=(T, H, W)) * ocean).astype(np.float32),
            "drivers": r.normal(size=(T, C, H, W)).astype(np.float32),
            "ocean": ocean,
            "obs_chl": r.normal(size=(T, H, W)).astype(np.float32),
            "obs_mask": (r.random((T, H, W)) > 0.5).astype(np.float32),
            "split": np.array([0, 6, 7, 8, 9, 12], dtype=np.int64)}


def test_roundtrip_is_exact(tmp_path):
    d = _toy()
    p = str(tmp_path / "t.xlsx")
    write_excel(d, p)
    back, blanks = clean(read_excel(p))
    assert not blanks
    for k in d:
        assert back[k].shape == d[k].shape and back[k].dtype == d[k].dtype, k
        assert np.array_equal(back[k], d[k]), k


def test_blank_cells_become_zero_and_are_reported(tmp_path):
    d = _toy()
    d["obs_chl"][3, 1, 2] = np.nan
    p = str(tmp_path / "t.xlsx")
    write_excel(d, p)
    back, blanks = clean(read_excel(p))
    assert blanks == {"obs_chl": 1} and back["obs_chl"][3, 1, 2] == 0.0


def test_dataset_without_satellite_sheets(tmp_path):
    d = _toy()
    d.pop("obs_chl"), d.pop("obs_mask")
    p = str(tmp_path / "t.xlsx")
    write_excel(d, p)
    back, _ = clean(read_excel(p))
    assert "obs_chl" not in back and back["drivers"].shape == d["drivers"].shape


def test_grid_too_wide_for_excel_is_refused(tmp_path):
    d = _toy(T=2, H=130, W=130, C=1)
    with pytest.raises(ValueError):
        write_excel(d, str(tmp_path / "t.xlsx"))
