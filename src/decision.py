"""
Decision rules for the log-likelihood-ratio statistic  l = ln Lambda(R)   (Van Trees Sec. 2.2).

Every rule has the form  "decide H1 if l > gamma",  differing only in how gamma is chosen:

  Bayes            gamma = ln eta,  eta = P0 (C10 - C00) / [P1 (C01 - C11)]         (eq. 2.2 - Bayes criterion)
  min-Pe           Bayes with 0/1 costs: gamma = ln(P0/P1)  [theory]  or the empirical minimiser of Pe
  Neyman-Pearson   gamma = the (1-alpha) quantile of l under H0   => P_F = alpha     (Sec. 2.2.2)
  minimax          costs equal & P_F C_F = P_M C_M  => the 'equal error' point P_F = P_M
Performance is the ROC: P_D(P_F) traced by sweeping gamma.
"""
import numpy as np
from scipy.stats import rankdata


def bayes_log_eta(p1=0.5, C00=0.0, C01=1.0, C10=1.0, C11=0.0):
    """C_ij = cost of deciding H_i when H_j is true."""
    p0 = 1 - p1
    return float(np.log(p0 * (C10 - C00)) - np.log(p1 * (C01 - C11)))


def auc(s0, s1):
    """Area under the ROC = P(l1 > l0) (Mann-Whitney; ties count 1/2)."""
    n0, n1 = len(s0), len(s1)
    if n0 == 0 or n1 == 0:
        return np.nan
    r = rankdata(np.concatenate([s0, s1]))
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def sweep(s0, s1):
    """All distinct operating points.  Returns thresholds, PF, PD  (decide H1 if score > threshold)."""
    s = np.concatenate([s0, s1])
    lab = np.concatenate([np.zeros(len(s0)), np.ones(len(s1))])
    o = np.argsort(s, kind="mergesort")
    s, lab = s[o], lab[o]
    last = np.r_[s[1:] != s[:-1], True]
    c0, c1 = np.cumsum(1 - lab)[last], np.cumsum(lab)[last]
    PF, PD = 1 - c0 / len(s0), 1 - c1 / len(s1)
    sv = s[last]
    # candidate thresholds: below the smallest score (flag everything), midpoints, above the largest (flag nothing)
    thr = np.r_[sv[0] - 1e-9, (sv[:-1] + sv[1:]) / 2, sv[-1] + 1e-9]
    PF = np.r_[1.0, PF]
    PD = np.r_[1.0, PD]
    return thr, PF, PD


def roc_curve(s0, s1):
    _, PF, PD = sweep(s0, s1)
    return PF, PD


def thr_np(s0, alpha):
    """Neyman-Pearson: smallest threshold with empirical P_F <= alpha."""
    return float(np.quantile(s0, 1 - alpha, method="higher"))


def thr_minpe(s0, s1, p1=0.5):
    thr, PF, PD = sweep(s0, s1)
    pe = (1 - p1) * PF + p1 * (1 - PD)
    return float(thr[np.argmin(pe)])


def thr_eer(s0, s1):
    thr, PF, PD = sweep(s0, s1)
    return float(thr[np.argmin(np.abs(PF - (1 - PD)))])


def rates(s0, s1, gamma):
    PF = float(np.mean(s0 > gamma)) if len(s0) else np.nan
    PD = float(np.mean(s1 > gamma)) if len(s1) else np.nan
    return PF, PD


def balanced_acc(PF, PD):
    return 0.5 * ((1 - PF) + PD)
