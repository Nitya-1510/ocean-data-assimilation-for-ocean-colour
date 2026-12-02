import torch

from config import Config
from ocean_da.da.losses import koopman_reg
from ocean_da.models.koopman import (DYNAMICS_TYPES, GRUDynamics, KoopmanDynamics, MLPDynamics,
                                     UnstableKoopman, build_dynamics)
from ocean_da.models.lklg import LKLG

H = W = 16


def test_no_forcing_koopman_equals_matrix_exponential():
    torch.manual_seed(0)
    k = KoopmanDynamics(8, 3, 0.01, use_forcing=False)
    z = torch.randn(2, 8)
    assert k.B is None
    assert torch.allclose(k.propagate(z, torch.randn(2, 3)), z @ torch.matrix_exp(k.K()).T, atol=1e-5)


def test_forcing_term_matches_small_steps():
    torch.manual_seed(0)
    k = KoopmanDynamics(8, 3, 0.01)
    z, u = torch.randn(2, 8), torch.randn(2, 3)
    assert torch.allclose(k.propagate(z, u, 1.0), k.propagate(k.propagate(z, u, 0.5), u, 0.5), atol=1e-4)


def test_unconstrained_k_can_be_unstable_but_stable_k_cannot():
    torch.manual_seed(0)
    u = UnstableKoopman(8, 3)
    with torch.no_grad():
        u.A.copy_(torch.eye(8) * 0.3)                       # growing mode
    assert u.eigenvalues().real.max() > 0
    z = torch.ones(1, 8)
    for _ in range(60):
        z = u.propagate(z, torch.zeros(1, 3))
    assert z.abs().max() > 1e4                              # blows up
    k = KoopmanDynamics(8, 3, 0.01)
    with torch.no_grad():
        k.S.normal_(0, 2.0)
        k.L.normal_(0, 2.0)
    assert k.eigenvalues().real.max() <= -0.01 + 1e-4


def test_mlp_and_gru_shapes_with_and_without_forcing():
    z, u = torch.randn(3, 8), torch.randn(3, 4)
    for use in (True, False):
        for mod in (MLPDynamics(8, 4, 16, use), GRUDynamics(8, 4, use)):
            assert mod.propagate(z, u if use else None).shape == (3, 8)
            assert torch.isnan(mod.eigenvalues().real).all()


def test_model_builds_and_steps_for_every_dynamics_and_forcing_choice():
    for dyn in DYNAMICS_TYPES:
        for forcing in (True, False):
            cfg = Config()
            cfg.model.dynamics, cfg.model.use_forcing = dyn, forcing
            m = LKLG(cfg, H, W, 3, torch.ones(H, W)).eval()
            assert (m.driver_enc is None) == (not forcing)
            x0, u = torch.zeros(2, 1, H, W), torch.randn(2, 3, H, W)
            out, st = m.step(m.init_state(x0, u), u, None)
            assert out.analysis.shape == (2, 1, H, W) and torch.isfinite(st.z).all()


def test_koopman_reg_is_skipped_for_non_koopman_dynamics():
    cfg = Config()
    cfg.model.dynamics = "mlp"
    m = LKLG(cfg, H, W, 3, torch.ones(H, W))
    assert koopman_reg(m, 1.0) == 0.0
    assert build_dynamics(cfg.model).__class__ is MLPDynamics
