"""Pure-numpy Gaussian smoothing (replaces scipy.ndimage.gaussian_filter, which some
locked-down Windows machines block). Edge handling = 'nearest' (edge values repeated)."""
import numpy as np


def gaussian_filter(a, sigma):
    a = np.asarray(a, dtype=np.float64)
    sig = (sigma,) * a.ndim if np.isscalar(sigma) else tuple(sigma)
    for ax, s in enumerate(sig):
        if s <= 0:
            continue
        r = max(1, int(4.0 * s + 0.5))
        x = np.arange(-r, r + 1)
        k = np.exp(-0.5 * (x / s) ** 2)
        k /= k.sum()
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r, r)
        p = np.pad(a, pad, mode="edge")
        n = a.shape[ax]
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            sl = [slice(None)] * a.ndim
            sl[ax] = slice(i, i + n)
            out += w * p[tuple(sl)]
        a = out
    return a
