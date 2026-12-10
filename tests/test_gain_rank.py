import importlib.util
import os

import torch

from config import Config
from ocean_da.models.lklg import LKLG

H = W = 16
_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "run_ablation_gain_rank.py")
_s = importlib.util.spec_from_file_location("run_ablation_gain_rank", _p)
runner = importlib.util.module_from_spec(_s)
_s.loader.exec_module(runner)


def _model(v):
    return LKLG(runner.make_cfg(Config(), v), H, W, 3, torch.ones(H, W))


def test_make_cfg_sets_rank_or_dense_and_leaves_the_base_alone():
    base = Config()
    assert runner.make_cfg(base, "rank_8").model.rank_gain == 8
    assert runner.make_cfg(base, "rank_8").model.gain_type == "attention"
    assert runner.make_cfg(base, "dense").model.gain_type == "dense"
    assert base.model.rank_gain == 32 and base.model.gain_type == "attention"


def test_gain_parameters_grow_with_rank():
    n = [sum(p.numel() for p in _model(f"rank_{k}").gain.parameters()) for k in runner.RANKS]
    assert n == sorted(n) and len(set(n)) == len(n)


def test_every_variant_steps_with_observations():
    from ocean_da.data.observations import build_obs
    for v in runner.VARIANTS:
        m = _model(v).eval()
        x0, u = torch.zeros(2, 1, H, W), torch.randn(2, 3, H, W)
        obs = build_obs(torch.randn(2, 1, H, W), torch.ones(2, 1, H, W), torch.ones(H, W), 0.1, 64)
        out, st = m.step(m.init_state(x0, u), u, obs)
        assert out.analysis.shape == (2, 1, H, W) and torch.isfinite(st.z).all(), v


def test_stage1_weights_transfer_between_variants():
    src = _model("rank_32")
    w = runner.stage1_weights(src)
    assert w and not any(k.startswith("gain.") for k in w)
    for v in runner.VARIANTS:
        dst = _model(v)
        runner.load_stage1(dst, w)                                   # must not raise
        k0 = next(iter(w))
        assert torch.equal(dst.state_dict()[k0], w[k0])
