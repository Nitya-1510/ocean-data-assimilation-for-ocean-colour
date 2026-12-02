import copy
from dataclasses import replace

import torch

from config import Config
from ocean_da.data.masks import random_cloud_masks
from ocean_da.data.observations import build_obs
from ocean_da.models.gain import DenseGain, GainNetwork, IdentityGain, KalmanGain, build_gain
from ocean_da.models.lklg import LKLG

H = W = 16


def _obs(n=40):
    torch.manual_seed(0)
    o = torch.ones(H, W)
    f = torch.randn(2, 1, H, W)
    return build_obs(f, random_cloud_masks(2, H, W, 0.5, o), o, 0.1, n), o


def _kalman():
    k = KalmanGain(8, H * W, 0.1)
    torch.manual_seed(1)
    k.set_statistics(torch.randn(H * W, 8), torch.eye(8))
    return k


def _gains():
    return {
        "attention": GainNetwork(r=8, d=16, mem=4, rank=4, n_freq=3, heads=2),
        "no_memory": GainNetwork(r=8, d=16, mem=4, rank=4, n_freq=3, heads=2, use_memory=False),
        "identity": IdentityGain(8, 3),
        "dense": DenseGain(8, H * W),
        "kalman": _kalman(),
    }


def test_shapes_and_order_and_padding_invariance():
    ob, _ = _obs()
    z = torch.randn(2, 8)
    innov = torch.randn(2, 40) * ob.valid
    perm = torch.randperm(40)
    ob2 = replace(ob, values=ob.values[:, perm], coords=ob.coords[:, perm], valid=ob.valid[:, perm], idx=ob.idx[:, perm])
    pad = lambda t: torch.cat([t, torch.zeros_like(t[:, :10])], 1)
    ob3 = replace(ob, values=pad(ob.values), coords=pad(ob.coords), valid=torch.cat([ob.valid, torch.zeros(2, 10, dtype=torch.bool)], 1),
                  idx=pad(ob.idx))
    for name, g in _gains().items():
        g.eval()
        base = g(z, ob, innov)
        assert base.shape == (2, 8), name
        assert torch.allclose(base, g(z, ob2, innov[:, perm]), atol=1e-4), name + " depends on observation order"
        assert torch.allclose(base, g(z, ob3, pad(innov)), atol=1e-4), name + " depends on padding"


def test_kalman_matches_textbook_formula():
    ob, _ = _obs(20)
    k = _kalman()
    innov = torch.randn(2, 20) * ob.valid
    out = k(torch.zeros(2, 8), ob, innov)
    for b in range(2):
        v = ob.valid[b]
        Hm = k.D[ob.idx[b][v]]                                   # [m,r]
        P = torch.linalg.inv(k.Pinv)
        K = P @ Hm.T @ torch.linalg.inv(Hm @ P @ Hm.T + 0.1 ** 2 * torch.eye(Hm.shape[0]))
        assert torch.allclose(out[b], K @ innov[b][v], atol=1e-3)


def test_unfitted_kalman_is_identity_of_background():
    ob, _ = _obs()
    k = KalmanGain(8, H * W, 0.1)
    assert k(torch.randn(2, 8), ob, torch.randn(2, 40)).abs().max() == 0


def test_model_builds_for_every_gain_type():
    for kind in ("attention", "none", "identity", "dense", "kalman"):
        cfg = Config()
        cfg.model.gain_type = kind
        m = LKLG(cfg, H, W, 3, torch.ones(H, W))
        assert (m.gain is None) == (kind == "none")
        assert (m.refiner is None) == (kind == "none")
    cfg = Config()
    cfg.model.use_memory = False
    assert not hasattr(build_gain(cfg, H, W), "memory")


def test_none_gain_gives_analysis_equal_background():
    cfg = Config()
    cfg.model.gain_type = "none"
    m = LKLG(cfg, H, W, 3, torch.ones(H, W)).eval()
    ob, _ = _obs()
    x0, u = torch.zeros(2, 1, H, W), torch.randn(2, 3, H, W)
    out, _ = m.step(m.init_state(x0, u), u, ob)
    assert torch.equal(out.analysis, out.background)
