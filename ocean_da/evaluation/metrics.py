"""
metrics.py -- scores, all computed over ocean pixels only.

detection precision / recall / f1 / accuracy of "bloom or not" (truth above a threshold), over ocean pixels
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


def detection(pred, truth, ocean, thr=1.0):
    """Turn the map into a yes/no question: is this pixel a bloom (value above thr)? Score the yes/no answers.
    precision = of the pixels called bloom, how many really were; recall = of the real blooms, how many were found;
    f1 = their harmonic mean; accuracy = share of ALL pixels called correctly (dominated by the non-bloom class)."""
    p, t = _sel(pred, ocean) > thr, _sel(truth, ocean) > thr
    tp, fp = float((p & t).sum()), float((p & ~t).sum())
    fn, tn = float((~p & t).sum()), float((~p & ~t).sum())
    nan = float("nan")
    prec = tp / (tp + fp) if tp + fp > 0 else nan
    rec = tp / (tp + fn) if tp + fn > 0 else nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else nan
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1.0),
            "bloom_rate": (tp + fn) / max(tp + fp + fn + tn, 1.0)}
