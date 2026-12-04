import importlib.util
import os

import torch

from config import Config
from ocean_da.models.lklg import LKLG

H = W = 16
_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "run_ablation_latent_dim.py")
_s = importlib.util.spec_from_file_location("run_ablation_latent_dim", _p)
runner = importlib.util.module_from_spec(_s)
_s.loader.exec_module(runner)


def test_make_cfg_sets_r_and_caps_the_gain_rank():
    base = Config()
    for r in (16, 32, 64, 128, 256):
        c = runner.make_cfg(base, r)
        assert c.model.r == r and c.model.rank_gain == min(base.model.rank_gain, r)
        assert c.run.name == f"abl_latent_r{r}"
    assert base.model.r == 64                              # the base config is not modified


def test_every_latent_size_builds_steps_and_grows_the_model():
    sizes, params = [], []
    for r in (16, 32, 64, 128):
        cfg = runner.make_cfg(Config(), r)
        m = LKLG(cfg, H, W, 3, torch.ones(H, W)).eval()
        x0, u = torch.zeros(2, 1, H, W), torch.randn(2, 3, H, W)
        out, st = m.step(m.init_state(x0, u), u, None)
        assert out.analysis.shape == (2, 1, H, W) and st.z.shape == (2, r)
        sizes.append(r)
        params.append(sum(p.numel() for p in m.parameters()))
    assert params == sorted(params)                        # bigger r, more parameters
