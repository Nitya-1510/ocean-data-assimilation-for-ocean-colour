import torch

from ocean_da.data.masks import random_cloud_masks
from ocean_da.data.observations import build_obs, split_obs
from ocean_da.data.synthetic import make_synthetic


def _ocean(H=16, W=16):
    o = torch.ones(H, W)
    o[:, :3] = 0
    return o


def test_masks_gap_and_land():
    o = _ocean()
    m = random_cloud_masks(4, 16, 16, 0.5, o)
    assert (m * (1 - o) == 0).all()                      # land never observed
    assert 0.2 < m.mean() < 0.6


def test_obs_grid_and_list_views_agree():
    o = _ocean()
    f = torch.randn(3, 1, 16, 16)
    m = random_cloud_masks(3, 16, 16, 0.4, o)
    ob = build_obs(f, m, o, 0.1, 64)
    flat = ob.y_grid.flatten(1)
    assert torch.allclose(flat.gather(1, ob.idx) * ob.valid, ob.values * ob.valid)
    assert (ob.mask.flatten(1).sum(1) == ob.valid.sum(1)).all()


def test_split_obs_disjoint():
    o = _ocean()
    f = torch.randn(2, 1, 16, 16)
    ob = build_obs(f, random_cloud_masks(2, 16, 16, 0.3, o), o, 0.0, 128)
    inp, hm, hv = split_obs(ob, 0.3)
    assert (inp.mask * hm).sum() == 0
    assert torch.allclose(inp.mask + hm, ob.mask)


def test_synthetic_shapes():
    d = make_synthetic(T=200, H=16, W=16, n_drivers=3, obs_noise=0.1, seed=0)
    assert d["chl"].shape == (200, 16, 16) and d["drivers"].shape == (200, 3, 16, 16)
    s = d["split"]
    assert s[1] < s[2] and s[3] < s[4]                   # blocks do not overlap
