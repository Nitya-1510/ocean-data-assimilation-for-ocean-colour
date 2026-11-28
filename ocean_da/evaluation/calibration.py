"""
calibration.py -- is the predicted uncertainty honest?

For a calibrated Gaussian, the standardised error z = (error / sigma) is N(0,1):
  coverage at 1 sigma ~ 0.683, at 2 sigma ~ 0.954. We also report the mean of z^2 (should be ~1;
  >1 means over-confident). Computed on the pooled analysis fields of one evaluation run.
"""
import torch

from .metrics import coverage


def calibration_report(pred, logvar, truth, ocean):
    if logvar is None:
        return None
    o = ocean.flatten().bool()
    e = (pred - truth).flatten(2)[:, :, o]
    s2 = torch.exp(logvar.flatten(2)[:, :, o])
    return {"cov_1sigma": coverage(pred, logvar, truth, ocean, 1.0),
            "cov_2sigma": coverage(pred, logvar, truth, ocean, 2.0),
            "mean_z2": float((e ** 2 / s2).mean())}
