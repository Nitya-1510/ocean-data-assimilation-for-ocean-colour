"""
metrics.py -- scores, all computed over ocean pixels only.

rmse     root mean squared error (same units as the field; lower is better)
bias     mean error (does the method systematically over- or under-estimate?)
acc      anomaly correlation: how well the SPATIAL PATTERN is reproduced, independent of scale
coverage fraction of pixels whose true value lies within +/-1 predicted sigma. A calibrated Gaussian
         gives 0.683; far below = over-confident, far above = under-confident.
"""
import torch


def _sel(t, ocean):
    return t.flatten(2)[:, :, ocean.flatten().bool()]


def rmse(pred, truth, ocean):
    return float(((_sel(pred, ocean) - _sel(truth, ocean)) ** 2).mean().sqrt())


def bias(pred, truth, ocean):
    return float((_sel(pred, ocean) - _sel(truth, ocean)).mean())


def acc(pred, truth, ocean):
    p, t = _sel(pred, ocean), _sel(truth, ocean)
    p, t = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
    c = (p * t).sum(-1) / ((p ** 2).sum(-1).sqrt() * (t ** 2).sum(-1).sqrt() + 1e-8)
    return float(c.mean())


def coverage(pred, logvar, truth, ocean, k=1.0):
    if logvar is None:
        return float("nan")
    e = (_sel(pred, ocean) - _sel(truth, ocean)).abs()
    s = torch.exp(0.5 * _sel(logvar, ocean))
    return float((e <= k * s).float().mean())
