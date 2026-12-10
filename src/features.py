"""
Per-window feature extraction.

For each window (C channels x T samples) and each frequency band b we keep

  S[b]   : C x C sample covariance      (sufficient statistic for a zero-mean Gaussian model)
  z[b]   : Fisher-z of the C(C-1)/2 distinct sample correlations   <-- the "correlation matrix" feature
  bp[b]  : per-channel band power (variance of band-filtered signal)
  temporal: per-channel log line-length, log kurtosis, log Hjorth mobility, log Hjorth complexity

Why Fisher z?  For N effectively-independent samples of two jointly-Gaussian
signals, the sample correlation r has a skewed, bounded distribution whose
variance depends on the true correlation rho: Var(r) ~ (1-rho^2)^2 / N (this is
the Cramer-Rao bound of Sec. 2.4.2 for the ML estimate).  The transform
z = atanh(r) is (approximately) Gaussian with *constant* variance 1/(N-3), which
is exactly what the general-Gaussian-problem machinery of Sec. 2.6 assumes.
"""
import numpy as np
from scipy import stats

from preprocess import (PreprocConfig, BANDS, band_filter, window_starts)


def _triu(C):
    return np.triu_indices(C, k=1)


def cov_to_fisher_z(S, eps=1e-6):
    """S: (..., C, C) covariance -> (..., C(C-1)/2) Fisher z of correlations."""
    d = np.sqrt(np.einsum("...ii->...i", S))
    R = S / (d[..., :, None] * d[..., None, :] + 1e-30)
    iu = _triu(S.shape[-1])
    r = np.clip(R[..., iu[0], iu[1]], -1 + eps, 1 - eps)
    return np.arctanh(r)


def extract_file_features(X, fs, cfg: PreprocConfig, rng=None):
    """X: (C, N) microvolts at fs.  Returns dict of per-window arrays (or None if no valid window)."""
    C, N = X.shape
    if cfg.reference == "car":
        X = X - X.mean(axis=0, keepdims=True)
    elif cfg.reference != "none":
        raise ValueError(cfg.reference)

    starts, T = window_starts(N, fs, cfg)
    if len(starts) == 0:
        return None

    # --- artifact rejection on the broadband signal ---------------------------------
    broad = band_filter(X, fs, *BANDS["broad"])
    idx = starts[:, None] + np.arange(T)[None]                  # (W, T)
    Wb = broad[:, idx]                                          # (C, W, T)
    ptp = Wb.max(axis=2) - Wb.min(axis=2)                       # (C, W)
    sd = Wb.std(axis=2)
    ok = (ptp.max(axis=0) < cfg.reject_uv) & (sd.min(axis=0) > cfg.flat_uv)
    n_rej = int((~ok).sum())
    if ok.sum() == 0:
        return None
    keep = np.flatnonzero(ok)
    if cfg.max_win_per_subject and len(keep) > cfg.max_win_per_subject:
        rng = rng or np.random.default_rng(cfg.seed)
        keep = np.sort(rng.choice(keep, cfg.max_win_per_subject, replace=False))
    starts = starts[keep]
    Wb = Wb[:, keep]                                            # (C, W, T)
    W = len(keep)

    # --- covariance / correlation per band --------------------------------------------
    nb = len(cfg.bands)
    S = np.empty((W, nb, C, C), dtype=np.float32)
    Z = np.empty((W, nb, C * (C - 1) // 2), dtype=np.float32)
    BP = np.empty((W, nb, C), dtype=np.float32)
    for bi, b in enumerate(cfg.bands):
        xb = band_filter(X, fs, *BANDS[b]) if b != "broad" else broad
        xw = xb[:, starts[:, None] + np.arange(T)[None]]        # (C, W, T)
        xw = xw - xw.mean(axis=2, keepdims=True)
        Sb = np.einsum("cwt,dwt->wcd", xw, xw) / T              # (W, C, C)
        S[:, bi] = Sb
        Z[:, bi] = cov_to_fisher_z(Sb)
        BP[:, bi] = np.einsum("wcc->wc", Sb)

    # --- temporal features (broadband) ------------------------------------------------
    dx = np.diff(Wb, axis=2)
    ll = np.log(np.abs(dx).mean(axis=2) + 1e-9)                 # (C, W)
    kurt = np.log(stats.kurtosis(Wb, axis=2, fisher=False) + 1e-9)
    mob = np.sqrt(dx.var(axis=2) / (Wb.var(axis=2) + 1e-12))
    ddx = np.diff(dx, axis=2)
    mob2 = np.sqrt(ddx.var(axis=2) / (dx.var(axis=2) + 1e-12))
    cplx = mob2 / (mob + 1e-12)
    TMP = np.stack([ll, kurt, np.log(mob + 1e-9), np.log(cplx + 1e-9)], axis=0)  # (4, C, W)
    TMP = np.transpose(TMP, (2, 0, 1)).astype(np.float32)       # (W, 4, C)

    return dict(S=S, Z=Z, BP=BP, TMP=TMP, start=starts / fs, n_rejected=n_rej, n_total=len(ok))
