"""Classical cloud-removal / gap-filling baselines (numpy only).

Conventions (all functions):
    data : (T, H, W) float array, values at observed pixels (anything elsewhere)
    mask : (T, H, W) bool/0-1 array, True = observed (cloud-free ocean pixel)
    ocean: optional (H, W) bool array, True = ocean (land is never filled)
Return: (T, H, W) filled field. Observed pixels are kept as they are.
"""
from __future__ import annotations
import numpy as np
from ocean_da.baselines._smooth import gaussian_filter


# --------------------------------------------------------------------------- DINEOF
def _eof_fill(X, M, k, max_iter, tol):
    """Iterative truncated-SVD fill of matrix X (T x P); M True = observed."""
    Xf = X.copy()
    Xf[~M] = 0.0                       # data are anomalies (mean removed) -> 0 is the first guess
    prev = np.inf
    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(Xf, full_matrices=False)
        R = (U[:, :k] * s[:k]) @ Vt[:k]
        Xf[~M] = R[~M]
        change = np.sqrt(np.mean((R[~M] - Xf[~M]) ** 2)) if (~M).any() else 0.0
        # convergence on the change of the reconstructed missing values
        cur = np.mean(R[~M] ** 2) if (~M).any() else 0.0
        if abs(prev - cur) < tol * max(cur, 1e-12):
            break
        prev = cur
    return Xf, R


def dineof(data, mask, ocean=None, k_max=15, cv_frac=0.03, max_iter=200, tol=1e-5,
           k=None, seed=0):
    """DINEOF (Beckers & Rixen 2003). Chooses the number of EOFs by cross-validation:
    `cv_frac` of the valid pixels are withheld, and k with the lowest RMSE on them wins."""
    T, H, W = data.shape
    mask = mask.astype(bool)
    if ocean is None:
        ocean = mask.any(0)
    # keep only pixels with at least a few observations (otherwise EOFs cannot constrain them)
    use = ocean & (mask.sum(0) >= max(3, int(0.02 * T)))
    X = data.reshape(T, -1)[:, use.ravel()].astype(np.float64)
    M = mask.reshape(T, -1)[:, use.ravel()]
    mean = np.where(M.sum(0) > 0, (X * M).sum(0) / np.maximum(M.sum(0), 1), 0.0)
    Xa = X - mean                                   # anomalies about the temporal mean

    if k is None:
        rng = np.random.default_rng(seed)
        idx = np.argwhere(M)
        sel = idx[rng.choice(len(idx), size=max(20, int(cv_frac * len(idx))), replace=False)]
        Mcv = M.copy()
        Mcv[sel[:, 0], sel[:, 1]] = False
        best, k = np.inf, 1
        for kk in range(1, min(k_max, min(Xa.shape) - 1) + 1):
            _, R = _eof_fill(Xa, Mcv, kk, max_iter, tol)
            err = np.sqrt(np.mean((R[sel[:, 0], sel[:, 1]] - Xa[sel[:, 0], sel[:, 1]]) ** 2))
            if err < best:
                best, k = err, kk
    _, R = _eof_fill(Xa, M, k, max_iter, tol)
    Xout = np.where(M, X, R + mean)

    out = np.full((T, H * W), np.nan)
    out[:, use.ravel()] = Xout
    out = out.reshape(T, H, W)
    # pixels with too few observations -> fall back to the mean of the observed values
    fallback = np.nanmean(np.where(mask, data, np.nan))
    out = np.where(np.isnan(out), np.where(mask, data, fallback), out)
    out = np.where(mask, data, out)
    out.flags.writeable = True
    dineof.k_used = k
    return out.astype(data.dtype)


# --------------------------------------------------------------- space-time kernel fill
def spatiotemporal_fill(data, mask, sigma_xy=2.0, sigma_t=1.5, min_weight=1e-3):
    """Spatiotemporal gap filling by normalised convolution with a Gaussian space-time kernel:
        fill = G*(mask*data) / G*(mask)
    Cheap, no training; a strong simple reference. Where the kernel weight is too small
    (very large gaps) it widens the kernel x2 and finally falls back to the global mean."""
    m = mask.astype(np.float64)
    d = np.where(mask, data, 0.0).astype(np.float64)
    out = np.full_like(d, np.nan)
    for scale in (1.0, 2.0, 4.0):
        sig = (sigma_t * scale, sigma_xy * scale, sigma_xy * scale)
        num = gaussian_filter(d, sig)
        den = gaussian_filter(m, sig)
        ok = (den > min_weight) & np.isnan(out)
        out[ok] = num[ok] / den[ok]
    out = np.where(np.isnan(out), d[mask].mean(), out)
    return np.where(mask, data, out).astype(data.dtype)
