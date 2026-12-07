import torch

from ocean_da.data.gapfill import fill_eof, fill_spatial

H = W = 16


def _setup(B=2, L=12, miss=0.4, seed=0):
    g = torch.Generator().manual_seed(seed)
    ocean = torch.ones(H, W)
    ocean[:, :2] = 0                                                       # a strip of land
    a, b = torch.randn(L, 3, generator=g), torch.randn(3, H * W, generator=g)
    x = (a @ b).view(1, L, 1, H, W).repeat(B, 1, 1, 1, 1) * ocean          # a rank-3 field
    m = (torch.rand(B, L, 1, H, W, generator=g) > miss).float() * ocean
    return x, m, ocean


def test_observed_pixels_are_kept_and_land_stays_zero():
    x, m, ocean = _setup()
    for f in (fill_spatial, fill_eof):
        out = f(x * m, m, ocean)
        assert out.shape == x.shape and torch.isfinite(out).all()
        assert torch.allclose(out * m, x * m)
        assert out[..., :2].abs().max() == 0


def test_spatial_fill_is_exact_for_a_constant_field():
    ocean = torch.ones(H, W)
    x = torch.full((1, 3, 1, H, W), 0.7)
    m = (torch.rand(1, 3, 1, H, W) > 0.5).float()
    assert torch.allclose(fill_spatial(x * m, m, ocean), x, atol=1e-4)


def test_eof_fill_recovers_a_low_rank_field_better_than_spatial_fill():
    x, m, ocean = _setup(miss=0.4)
    e_eof = ((fill_eof(x * m, m, ocean, k=3) - x) ** 2).mean()
    e_sp = ((fill_spatial(x * m, m, ocean) - x) ** 2).mean()
    assert e_eof < e_sp


def test_fully_cloudy_day_gives_zero_not_nan():
    ocean = torch.ones(H, W)
    out = fill_spatial(torch.zeros(1, 2, 1, H, W), torch.zeros(1, 2, 1, H, W), ocean)
    assert torch.isfinite(out).all() and out.abs().max() == 0
