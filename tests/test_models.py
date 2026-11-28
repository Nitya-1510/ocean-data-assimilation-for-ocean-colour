import math

import torch

from config import Config
from ocean_da.data.masks import random_cloud_masks
from ocean_da.data.observations import build_obs
from ocean_da.models.gain import GainNetwork
from ocean_da.models.koopman import KoopmanDynamics
from ocean_da.models.lklg import LKLG
from ocean_da.models.quantum_layer import QuantumLayer, _cnot, _ry


def test_koopman_matches_small_steps_and_is_stable():
    k = KoopmanDynamics(8, 3, 0.01)
    assert torch.linalg.eigvals(k.K()).real.max() <= -0.01 + 1e-5
    z, u = torch.randn(2, 8), torch.randn(2, 3)
    one = k.propagate(z, u, 1.0)
    zz = z
    for _ in range(2):                                   # two half steps must equal one full step
        zz = k.propagate(zz, u, 0.5)
    assert torch.allclose(one, zz, atol=1e-4)


def test_quantum_analytic():
    s = torch.zeros(1, 2, 2); s[0, 0, 0] = 1
    th = torch.tensor(math.pi / 3)
    s1 = _ry(s, th, 0, 2)
    assert abs(float(s1[0, 0, 0]) - math.cos(math.pi / 6)) < 1e-6
    flipped = _cnot(_ry(s, torch.tensor(math.pi), 0, 2), 0, 1)       # |00> -> |10> -> |11>
    assert abs(float(flipped[0, 1, 1]) - 1.0) < 1e-5
    q = QuantumLayer(4, 2)
    out = q(torch.randn(5, 4))
    assert out.shape == (5, 4) and out.abs().max() <= 1.0 + 1e-5
    out.sum().backward()
    assert q.w.grad is not None


def test_gain_permutation_and_padding_invariance():
    torch.manual_seed(0)
    H = W = 16
    o = torch.ones(H, W)
    f = torch.randn(2, 1, H, W)
    ob = build_obs(f, random_cloud_masks(2, H, W, 0.5, o), o, 0.1, 40)
    g = GainNetwork(r=8, d=16, mem=4, rank=4, n_freq=3, heads=2).eval()
    for p in g.u_head[-1].parameters():
        torch.nn.init.normal_(p, std=0.1)
    z = torch.randn(2, 8)
    innov = torch.randn(2, 40) * ob.valid
    base = g(z, ob, innov)
    perm = torch.randperm(40)
    from dataclasses import replace
    ob2 = replace(ob, values=ob.values[:, perm], coords=ob.coords[:, perm], valid=ob.valid[:, perm], idx=ob.idx[:, perm])
    assert torch.allclose(base, g(z, ob2, innov[:, perm]), atol=1e-4)
    pad = lambda t, v=0: torch.cat([t, torch.full_like(t[:, :10], v)], 1) if t.dim() == 2 else torch.cat([t, torch.zeros_like(t[:, :10])], 1)
    ob3 = replace(ob, values=pad(ob.values), coords=pad(ob.coords), valid=torch.cat([ob.valid, torch.zeros(2, 10, dtype=torch.bool)], 1),
                  idx=pad(ob.idx))
    assert torch.allclose(base, g(z, ob3, pad(innov)), atol=1e-4)


def _model():
    cfg = Config()
    cfg.model.r, cfg.model.mem_tokens, cfg.model.rank_gain = 16, 4, 8
    o = torch.ones(16, 16); o[:, :2] = 0
    return LKLG(cfg, 16, 16, 3, o), o


def test_cycle_smoke_no_obs_and_land_zero():
    m, o = _model()
    x, u = torch.randn(2, 1, 16, 16), torch.randn(2, 3, 16, 16)
    st = m.init_state(x, u)
    out, st = m.step(st, u, None)
    assert torch.isfinite(out.analysis).all() and (out.analysis[..., :2] == 0).all()
    ob = build_obs(x, random_cloud_masks(2, 16, 16, 0.5, o), o, 0.1, 64)
    out, st = m.step(st, u, ob)
    assert torch.isfinite(out.analysis).all() and out.logvar.shape == out.analysis.shape
    out.analysis.sum().backward()
