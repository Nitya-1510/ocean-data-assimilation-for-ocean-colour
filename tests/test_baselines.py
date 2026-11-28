import torch

from config import Config
from ocean_da.baselines.enoi import EnOI
from ocean_da.baselines.linear_kf import LinearEOF
from ocean_da.data.masks import random_cloud_masks
from ocean_da.data.observations import build_obs
from ocean_da.evaluation.scaling import _FakeData


def test_enoi_explicit_equals_localised():
    fd = _FakeData(16, 16, 3, "cpu", T=200)
    X = fd.chl[:60].flatten(1); X = (X - X.mean(0)) / 59 ** 0.5
    eof = LinearEOF(8).fit(fd)
    x = fd.chl[:2].unsqueeze(1)
    ob = build_obs(x, random_cloud_masks(2, 16, 16, 0.5, fd.ocean), fd.ocean, 0.1, 50)
    xb = x * 0
    a, la = EnOI(X, eof, 0.1, 16, 16, 3.0, False).analyse(xb, ob)
    b, lb = EnOI(X, eof, 0.1, 16, 16, 3.0, True).analyse(xb, ob)
    assert torch.allclose(a, b, atol=1e-4)


def test_enoi_moves_toward_observations():
    fd = _FakeData(16, 16, 3, "cpu", T=200)
    X = fd.chl[:80].flatten(1); X = (X - X.mean(0)) / 79 ** 0.5
    eof = LinearEOF(8).fit(fd)
    x = fd.chl[100:102].unsqueeze(1)
    ob = build_obs(x, random_cloud_masks(2, 16, 16, 0.3, fd.ocean), fd.ocean, 0.05, 200)
    xa, _ = EnOI(X, eof, 0.05, 16, 16, 3.0).analyse(x * 0, ob)
    err = lambda p: float(((p - x) ** 2 * ob.mask).sum() / ob.mask.sum())
    assert err(xa) < err(x * 0)
