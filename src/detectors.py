"""
Likelihood-ratio detectors (Van Trees, Part I, Chapter 2).

Every detector exposes
    fit(X, y, groups=None)   -> estimates the class-conditional densities from TRAINING data
    llr(X)                   -> ln Lambda(X) = ln p(X|H1) - ln p(X|H0)      (eq. 2.13-style log-LRT)
and the *decision* ("H1 if ln Lambda > ln eta") is made elsewhere (decision.py), so that Bayes,
Neyman-Pearson, minimax and minimum-Pe tests can all share the same statistic.

H0 = healthy (y = 0),  H1 = epileptic (y = 1).

NOTHING in this file is a discriminative learning algorithm.  The only "training" is estimation
of the parameters of class-conditional probability densities (ML estimates, Sec. 2.4.2) which the
assignment explicitly allows.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter1d


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------
def ml_cov(X, m=None):
    """Maximum-likelihood covariance estimate (1/N normalisation), Sec. 2.4.2."""
    m = X.mean(0) if m is None else m
    Xc = X - m
    return Xc.T @ Xc / len(X)


def _chol(K, ridge):
    """Cholesky of K + ridge*(tr K / p) I   ('diagonal loading': numerical regularisation of the ML estimate)."""
    p = K.shape[0]
    Kr = K + ridge * (np.trace(K) / p) * np.eye(p)
    L = np.linalg.cholesky(Kr)
    return Kr, L


def _mahal(X, m, L):
    Z = solve_triangular(L, (X - m).T, lower=True)
    return np.einsum("ij,ij->j", Z, Z)


def subject_t2(X, y, groups):
    """
    Per-feature 'deflection' at the SUBJECT level: Welch t^2 between the per-subject mean feature values
    of the two classes.  Used only to rank features inside the training fold (no test data involved).
    Subject-level (not window-level) because windows of one subject are not independent samples.
    """
    if groups is None:
        groups = np.arange(len(y))
    subj = np.unique(groups)
    M = np.stack([X[groups == s].mean(0) for s in subj])
    ys = np.array([y[groups == s][0] for s in subj])
    A, B = M[ys == 0], M[ys == 1]
    if len(A) < 2 or len(B) < 2:
        A, B = X[y == 0], X[y == 1]
    va, vb = A.var(0, ddof=1) / len(A), B.var(0, ddof=1) / len(B)
    return (B.mean(0) - A.mean(0)) ** 2 / (va + vb + 1e-12)


class _Base:
    top_k = None

    def _select(self, X, y, groups):
        if self.top_k is None or self.top_k >= X.shape[1]:
            self.idx_ = np.arange(X.shape[1])
        else:
            t2 = subject_t2(X, y, groups)
            self.idx_ = np.sort(np.argsort(-t2)[: self.top_k])
        return X[:, self.idx_]


# ----------------------------------------------------------------------------------------
# 1. General Gaussian problem (Sec. 2.6)
# ----------------------------------------------------------------------------------------
class GaussianLRT(_Base):
    """
    H_j :  r ~ N(m_j, K_j).   ln Lambda(R) is the difference of two quadratic forms, eq. (327):

        ln L = 1/2 (R-m0)^T Q0 (R-m0) - 1/2 (R-m1)^T Q1 (R-m1) + 1/2 ln|K0| - 1/2 ln|K1| ,   Q = K^{-1}

    cov = 'full'        K0 != K1  -> quadratic detector                       (Sec. 2.6, eq. 327)
                        with shrink = lam in [0,1]:  K_j <- (1-lam) K_j + lam K_pooled, an interpolation between the
                        quadratic test (lam=0) and the linear test of Sec. 2.6.1 (lam=1)
          'diag'        K0, K1 diagonal -> independent observations (sum of per-feature log-LRs)
          'pooled'      K0 = K1 = K -> LINEAR detector, performance fixed by d^2   (Sec. 2.6.1, eq. 339)
          'pooled_diag' K0 = K1 = diagonal
    The m_j, K_j are ML estimates from training windows (Sec. 2.4.2).
    """

    def __init__(self, cov="full", ridge=1e-2, top_k=None, shrink=0.0):
        self.cov, self.ridge, self.top_k, self.shrink = cov, ridge, top_k, shrink

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float64)
        Xs = self._select(X, y, groups)
        self.mu_, self.sd_ = Xs.mean(0), Xs.std(0) + 1e-9      # global standardisation (class-agnostic)
        Z = (Xs - self.mu_) / self.sd_
        Z0, Z1 = Z[y == 0], Z[y == 1]
        if len(Z0) < 2 or len(Z1) < 2:
            raise ValueError("need >=2 windows per class")
        self.m0, self.m1 = Z0.mean(0), Z1.mean(0)
        K0, K1 = ml_cov(Z0, self.m0), ml_cov(Z1, self.m1)
        n0, n1 = len(Z0), len(Z1)
        if self.cov in ("diag", "pooled_diag"):
            K0, K1 = np.diag(np.diag(K0)), np.diag(np.diag(K1))
        if self.cov == "full" and self.shrink > 0:
            Kp_ = (n0 * K0 + n1 * K1) / (n0 + n1)
            K0, K1 = (1 - self.shrink) * K0 + self.shrink * Kp_, (1 - self.shrink) * K1 + self.shrink * Kp_
        if self.cov in ("pooled", "pooled_diag"):
            Kp = (n0 * K0 + n1 * K1) / (n0 + n1)
            K0 = K1 = Kp
        self.K0, self.L0 = _chol(K0, self.ridge)
        if self.cov in ("pooled", "pooled_diag"):
            self.K1, self.L1 = self.K0, self.L0
        else:
            self.K1, self.L1 = _chol(K1, self.ridge)
        self.logdet0 = 2 * np.log(np.diag(self.L0)).sum()
        self.logdet1 = 2 * np.log(np.diag(self.L1)).sum()
        # deflection coefficient d^2 = dm^T Q dm  (exact for pooled; descriptive otherwise)
        dm = self.m1 - self.m0
        Kavg = 0.5 * (self.K0 + self.K1)
        self.d2 = float(dm @ np.linalg.solve(Kavg, dm))
        return self

    def llr(self, X):
        Z = (np.asarray(X, dtype=np.float64)[:, self.idx_] - self.mu_) / self.sd_
        q0 = _mahal(Z, self.m0, self.L0)
        q1 = _mahal(Z, self.m1, self.L1)
        return 0.5 * q0 - 0.5 * q1 + 0.5 * (self.logdet0 - self.logdet1)

    # exposed so bounds.py can compute mu(s) from the fitted model
    def params(self):
        return self.m0, self.K0, self.m1, self.K1


# ----------------------------------------------------------------------------------------
# 2. Nonparametric marginal densities (independent-observation LRT, Sec. 2.2)
# ----------------------------------------------------------------------------------------
class NaiveKDELRT(_Base):
    """
    Treat the features as conditionally independent given the hypothesis; estimate each 1-D class-conditional
    density with a smoothed histogram (a kernel density estimate); ln Lambda = sum_j ln p1(r_j)/p0(r_j).
    This is the 'N independent observations' LRT of Sec. 2.2 with densities estimated from data.
    Makes NO Gaussian assumption on marginals (useful for skewed features such as band power).
    """

    def __init__(self, top_k=None, n_grid=256, bw_factor=1.0):
        self.top_k, self.n_grid, self.bw_factor = top_k, n_grid, bw_factor

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float64)
        Xs = self._select(X, y, groups)
        p = Xs.shape[1]
        lo, hi = np.percentile(Xs, 0.5, axis=0), np.percentile(Xs, 99.5, axis=0)
        pad = 0.25 * (hi - lo) + 1e-9
        self.grid_ = np.linspace(lo - pad, hi + pad, self.n_grid).T          # (p, G)
        self.lr_ = np.empty((p, self.n_grid))
        for j in range(p):
            dens = []
            for c in (0, 1):
                x = Xs[y == c, j]
                h, edges = np.histogram(x, bins=self.n_grid, range=(self.grid_[j, 0], self.grid_[j, -1]), density=True)
                iqr = np.subtract(*np.percentile(x, [75, 25]))
                bw = 0.9 * min(x.std() + 1e-12, iqr / 1.34 + 1e-12) * len(x) ** (-0.2) * self.bw_factor
                binw = (self.grid_[j, -1] - self.grid_[j, 0]) / (self.n_grid - 1)
                d = gaussian_filter1d(h, sigma=max(bw / binw, 0.7), mode="nearest")
                dens.append(d)
            eps = 1e-3 * max(dens[0].max(), dens[1].max())
            self.lr_[j] = np.log(dens[1] + eps) - np.log(dens[0] + eps)
        return self

    def llr(self, X):
        Xs = np.asarray(X, dtype=np.float64)[:, self.idx_]
        out = np.zeros(len(Xs))
        for j in range(Xs.shape[1]):
            out += np.interp(Xs[:, j], self.grid_[j], self.lr_[j])
        return out


# ----------------------------------------------------------------------------------------
# 3. Covariance GLRT on the raw multichannel window (Sec. 2.5 + Sec. 2.6.2 'equal mean vectors')
# ----------------------------------------------------------------------------------------
def tyler_shape(S, n_iter=60, tol=1e-7, ridge=1e-3):
    """
    ML estimate of a class 'shape' matrix K (tr K = C) when every window w has an UNKNOWN scale sigma_w^2:
        S_w ~ sigma_w^2 K .   Profiling out sigma_w^2 = tr(K^-1 S_w)/C gives the fixed point
        K = (C/n) sum_w S_w / tr(K^-1 S_w)                         (Tyler's estimator, an ML estimate - Sec. 2.4.2)
    """
    n, C, _ = S.shape
    tr = np.einsum("wii->w", S)
    K = (S / tr[:, None, None] * C).mean(0)
    for _ in range(n_iter):
        Kr = K + ridge * np.eye(C)
        Q = np.linalg.inv(Kr)
        t = np.einsum("ij,wji->w", Q, S)
        Kn = (C / n) * np.einsum("w,wij->ij", 1.0 / t, S)
        Kn *= C / np.trace(Kn)
        if np.linalg.norm(Kn - K) / np.linalg.norm(K) < tol:
            K = Kn
            break
        K = Kn
    return K


class CovGLRT:
    """
    Zero-mean Gaussian multichannel window, T i.i.d. snapshots  x_t ~ N(0, sigma^2 K_j)  under H_j.
    The sample covariance S = (1/T) sum x_t x_t^T is a sufficient statistic (Sec. 2.2), and with a known
    scale the LRT is the quadratic test of Sec. 2.6.2, eq. (390):  tr[(Q0 - Q1) S] ><  threshold.

    The overall signal amplitude sigma^2 (electrode gain, skull thickness, ...) varies enormously between
    people and is a nuisance parameter: composite hypotheses (Sec. 2.5).  Maximising the likelihood over
    sigma^2 under each hypothesis (GLRT) gives the closed form (per-sample units, i.e. ln Lambda / T):

        ln Lambda_G = 1/2 [ C ln( tr(Q0 S) / tr(Q1 S) ) + ln|K0| - ln|K1| ]

    which is invariant to a common rescaling of the window.  K_0, K_1 are ML 'shape' estimates (Tyler).
    scale='glrt'  : the test above
    scale='known' : power-normalise each window (tr S = C) and use the plain quadratic test (eq. 390)
    """

    def __init__(self, C, scale="glrt", ridge=1e-3):
        self.C, self.scale, self.ridge = C, scale, ridge

    def fit(self, X, y, groups=None):
        S = np.asarray(X, dtype=np.float64).reshape(len(X), self.C, self.C)
        self.Q, self.logdet = [], []
        for c in (0, 1):
            Sc = S[y == c]
            if self.scale == "glrt":
                K = tyler_shape(Sc, ridge=self.ridge)
            else:
                tr = np.einsum("wii->w", Sc)
                K = (Sc / tr[:, None, None] * self.C).mean(0)
            K = K + self.ridge * np.eye(self.C)
            self.Q.append(np.linalg.inv(K))
            self.logdet.append(np.linalg.slogdet(K)[1])
        return self

    def llr(self, X):
        S = np.asarray(X, dtype=np.float64).reshape(len(X), self.C, self.C)
        tr = np.einsum("wii->w", S)
        t0 = np.einsum("ij,wji->w", self.Q[0], S)
        t1 = np.einsum("ij,wji->w", self.Q[1], S)
        if self.scale == "glrt":
            return 0.5 * (self.C * np.log(t0 / t1) + self.logdet[0] - self.logdet[1])
        Sn = S / tr[:, None, None] * self.C
        t0 = np.einsum("ij,wji->w", self.Q[0], Sn)
        t1 = np.einsum("ij,wji->w", self.Q[1], Sn)
        return 0.5 * (t0 - t1 + self.logdet[0] - self.logdet[1])


# ----------------------------------------------------------------------------------------
# 4. Fusion of conditionally independent feature groups: ln Lambda = sum_g ln Lambda_g
# ----------------------------------------------------------------------------------------
class SumFusion:
    """
    parts: list of (column_slice, factory).  If the groups were conditionally independent given the hypothesis,
    the joint log-LR is the SUM of the group log-LRs (Sec. 2.2, independent observations).  The independence
    assumption is only approximate for EEG, which is why the joint Gaussian detector is also evaluated.
    """

    def __init__(self, parts):
        self.parts = parts

    def fit(self, X, y, groups=None):
        self.models = [(sl, f().fit(X[:, sl], y, groups)) for sl, f in self.parts]
        return self

    def llr(self, X):
        return sum(m.llr(X[:, sl]) for sl, m in self.models)
