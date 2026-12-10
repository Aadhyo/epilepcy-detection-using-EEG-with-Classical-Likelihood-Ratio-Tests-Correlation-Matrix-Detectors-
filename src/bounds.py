"""
Performance bounds and approximations (Van Trees Sec. 2.7) for Gaussian hypotheses.

    mu(s) = ln  Integral p1(R)^s p0(R)^(1-s) dR                (semi-invariant moment generating function)

For H_j : N(m_j, K_j) this has the closed form (derived by completing the square):

    M = s Q1 + (1-s) Q0 ,   b = s Q1 m1 + (1-s) Q0 m0 ,   c = s m1' Q1 m1 + (1-s) m0' Q0 m0
    mu(s) = -1/2 [ s ln|K1| + (1-s) ln|K0| + ln|M| ] - 1/2 ( c - b' M^-1 b )

Chernoff bound on the Bayes error (priors P0, P1):  Pe <= P0^(1-s) P1^s exp(mu(s)),  minimised over s in [0,1];
s = 1/2 gives the Bhattacharyya bound.  For equal covariances, Pe = Q(d/2) exactly (Sec. 2.6.1).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm


def mu_gaussian(s, m0, K0, m1, K1):
    Q0, Q1 = np.linalg.inv(K0), np.linalg.inv(K1)
    M = s * Q1 + (1 - s) * Q0
    b = s * Q1 @ m1 + (1 - s) * Q0 @ m0
    c = s * m1 @ Q1 @ m1 + (1 - s) * m0 @ Q0 @ m0
    ld = lambda A: np.linalg.slogdet(A)[1]
    return float(-0.5 * (s * ld(K1) + (1 - s) * ld(K0) + ld(M)) - 0.5 * (c - b @ np.linalg.solve(M, b)))


def chernoff_gaussian(m0, K0, m1, K1, p1=0.5):
    p0 = 1 - p1
    f = lambda s: np.log(p0) * (1 - s) + np.log(p1) * s + mu_gaussian(s, m0, K0, m1, K1)
    res = minimize_scalar(f, bounds=(1e-4, 1 - 1e-4), method="bounded", options=dict(xatol=1e-5))
    out = dict(s_star=float(res.x), pe_chernoff=float(np.exp(res.fun)),
               pe_bhattacharyya=float(np.exp(f(0.5))), mu_half=mu_gaussian(0.5, m0, K0, m1, K1))
    return out


def pe_equal_cov(d2):
    """Equal covariance matrices, equal priors, eta=1:  Pe = Q(d/2)   (Sec. 2.6.1)."""
    return float(norm.sf(np.sqrt(d2) / 2))
