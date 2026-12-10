"""
Ground-truth checks of the detection machinery on SIMULATED data where the answer is known analytically.
Run:  python tests/test_statistics.py
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, multivariate_normal as mvn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import detectors as DET, decision as D, bounds as B, cv as CV

rng = np.random.default_rng(1)
PASS = []


def check(name, cond, info=""):
    PASS.append(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"   [{info}]" if info else ""))


# ---------------------------------------------------------------------------------------------
# 1. mu(s) closed form vs Monte-Carlo   (Sec. 2.7)
# ---------------------------------------------------------------------------------------------
p = 3
A = rng.normal(size=(p, p)); K0 = A @ A.T / p + 0.5 * np.eye(p)
A = rng.normal(size=(p, p)); K1 = A @ A.T / p + 0.5 * np.eye(p)
m0, m1 = np.zeros(p), np.array([0.5, -0.3, 0.2])
x = mvn(m0, K0).rvs(400000, random_state=2)
llr_true = mvn(m1, K1).logpdf(x) - mvn(m0, K0).logpdf(x)
for s in (0.25, 0.5, 0.8):
    mc = np.log(np.mean(np.exp(s * llr_true)))          # E_{p0}[(p1/p0)^s] = int p1^s p0^(1-s)
    check(f"mu(s={s}) closed form == Monte Carlo", abs(mc - B.mu_gaussian(s, m0, K0, m1, K1)) < 0.01,
          f"MC {mc:.4f} vs formula {B.mu_gaussian(s, m0, K0, m1, K1):.4f}")
check("mu(0)=mu(1)=0", abs(B.mu_gaussian(0, m0, K0, m1, K1)) < 1e-9 and abs(B.mu_gaussian(1, m0, K0, m1, K1)) < 1e-9)

# ---------------------------------------------------------------------------------------------
# 2. Equal covariances: linear LRT, Pe = Q(d/2), AUC = Phi(d/sqrt2)   (Sec. 2.6.1)
# ---------------------------------------------------------------------------------------------
p, n = 5, 20000
A = rng.normal(size=(p, p)); K = A @ A.T / p + 0.3 * np.eye(p)
dm = np.array([.4, -.3, .5, .2, -.1])
d2_true = dm @ np.linalg.solve(K, dm)
X = np.vstack([mvn(np.zeros(p), K).rvs(n, random_state=3), mvn(dm, K).rvs(n, random_state=4)])
y = np.r_[np.zeros(n), np.ones(n)].astype(int)
Xte = np.vstack([mvn(np.zeros(p), K).rvs(n, random_state=5), mvn(dm, K).rvs(n, random_state=6)])
det = DET.GaussianLRT("pooled", ridge=0).fit(X, y)
s = det.llr(Xte)
check("pooled: fitted d^2 ~ true d^2", abs(det.d2 - d2_true) / d2_true < 0.03, f"{det.d2:.3f} vs {d2_true:.3f}")
check("pooled: AUC = Phi(d/sqrt2)", abs(D.auc(s[y == 0], s[y == 1]) - norm.cdf(np.sqrt(d2_true / 2))) < 0.005)
pe_emp = 0.5 * (np.mean(s[y == 0] > 0) + np.mean(s[y == 1] <= 0))
check("pooled: Pe(eta=1) = Q(d/2)", abs(pe_emp - B.pe_equal_cov(d2_true)) < 0.006, f"{pe_emp:.4f} vs {B.pe_equal_cov(d2_true):.4f}")

# ---------------------------------------------------------------------------------------------
# 3. Unequal covariances: quadratic LRT ~ oracle; Chernoff bound >= true error   (Sec. 2.6, 2.7)
# ---------------------------------------------------------------------------------------------
m0, m1 = np.zeros(p), 0.15 * np.ones(p)
A = rng.normal(size=(p, p)); K0 = A @ A.T / p + 0.4 * np.eye(p)
K1 = K0 + np.diag([.8, .6, .1, .1, .5]) + 0.2 * np.ones((p, p))
tr = np.vstack([mvn(m0, K0).rvs(n, random_state=7), mvn(m1, K1).rvs(n, random_state=8)])
te = np.vstack([mvn(m0, K0).rvs(n, random_state=9), mvn(m1, K1).rvs(n, random_state=10)])
oracle = mvn(m1, K1).logpdf(te) - mvn(m0, K0).logpdf(te)
det = DET.GaussianLRT("full", ridge=0).fit(tr, y)
s = det.llr(te)
a_or, a_fit = D.auc(oracle[y == 0], oracle[y == 1]), D.auc(s[y == 0], s[y == 1])
check("full: estimated-LRT AUC ~ oracle-LRT AUC", abs(a_or - a_fit) < 0.004, f"{a_fit:.4f} vs oracle {a_or:.4f}")
check("full: llr matches oracle llr (corr)", np.corrcoef(s, oracle)[0, 1] > 0.999)
pe_or = 0.5 * (np.mean(oracle[y == 0] > 0) + np.mean(oracle[y == 1] <= 0))
ch = B.chernoff_gaussian(m0, K0, m1, K1)
check("Chernoff & Bhattacharyya bounds >= true Pe", ch["pe_chernoff"] >= pe_or - 1e-3 and ch["pe_bhattacharyya"] >= ch["pe_chernoff"] - 1e-9,
      f"Pe={pe_or:.4f} <= Chernoff {ch['pe_chernoff']:.4f} <= Bhatt {ch['pe_bhattacharyya']:.4f}")

# ---------------------------------------------------------------------------------------------
# 4. Covariance GLRT with unknown window-specific scale   (Sec. 2.5, 2.6.2)
# ---------------------------------------------------------------------------------------------
C, T, nw = 6, 60, 1500
def rand_shape(seed):
    r = np.random.default_rng(seed); A = r.normal(size=(C, C)); K = A @ A.T / C + 0.3 * np.eye(C)
    return K * C / np.trace(K)
Ka = rand_shape(11); Kb = Ka + 0.12 * rand_shape(12); Kb *= C / np.trace(Kb)   # close shapes -> non-trivial AUC
def windows(K, nwin, seed):
    r = np.random.default_rng(seed); L = np.linalg.cholesky(K); out = []
    for _ in range(nwin):
        sig2 = 10 ** r.uniform(-1, 1)                            # amplitude varies over 2 decades!
        x = (L @ r.normal(size=(C, T))) * np.sqrt(sig2)
        out.append(x @ x.T / T)
    return np.array(out)
Str = np.concatenate([windows(Ka, nw, 20), windows(Kb, nw, 21)]).reshape(2 * nw, -1)
Ste = np.concatenate([windows(Ka, nw, 22), windows(Kb, nw, 23)]).reshape(2 * nw, -1)
yy = np.r_[np.zeros(nw), np.ones(nw)].astype(int)
glr = DET.CovGLRT(C, "glrt").fit(Str, yy)
sg = glr.llr(Ste)
check("GLRT is scale invariant: llr(c S) = llr(S)", np.allclose(glr.llr(Ste[:50] * 7.3), glr.llr(Ste[:50])))
check("Tyler shape estimate recovers K (rel. err)", np.linalg.norm(DET.tyler_shape(Str[:nw].reshape(nw, C, C)) - Ka) / np.linalg.norm(Ka) < 0.1,
      f"{np.linalg.norm(DET.tyler_shape(Str[:nw].reshape(nw, C, C)) - Ka) / np.linalg.norm(Ka):.3f}")
# oracle that KNOWS K and the per-window scale cannot be beaten; the GLRT must come close
Qa, Qb = np.linalg.inv(Ka), np.linalg.inv(Kb)
S3 = Ste.reshape(-1, C, C)
sig_hat_a = np.einsum("ij,wji->w", Qa, S3) / C; sig_hat_b = np.einsum("ij,wji->w", Qb, S3) / C
oracle_glr = 0.5 * C * np.log(sig_hat_a / sig_hat_b) + 0.5 * (np.linalg.slogdet(Ka)[1] - np.linalg.slogdet(Kb)[1])
a1, a2 = D.auc(sg[yy == 0], sg[yy == 1]), D.auc(oracle_glr[yy == 0], oracle_glr[yy == 1])
naive = DET.CovGLRT(C, "known").fit(Str, yy); sn = naive.llr(Ste)   # power-normalise, ignore nuisance structure
check("estimated GLRT ~ GLRT with true K", abs(a1 - a2) < 0.01, f"AUC {a1:.4f} vs {a2:.4f}")
print(f"      (info) GLRT AUC {a1:.4f}; power-normalised quadratic test AUC {D.auc(sn[yy==0], sn[yy==1]):.4f}")

# ---------------------------------------------------------------------------------------------
# 5. Cross-validation: no leakage, permutation null ~ 0.5, subject-wise < window-wise
#    NOTE on power: with strong between-subject variability the AUC's sampling sd is ~0.14 for 24 subjects
#    (measured), so single-run checks use enough subjects / a strong enough effect to be meaningful.
# ---------------------------------------------------------------------------------------------
def sim_subjects(n_subj, wps, pfeat, effect, offset_sd, win_sd, seed):
    r = np.random.default_rng(seed)
    lab = np.r_[np.zeros(n_subj // 2), np.ones(n_subj // 2)].astype(int)
    X, y, g = [], [], []
    for i in range(n_subj):
        mean = r.normal(0, offset_sd, pfeat) + effect * lab[i] * np.linspace(1, 0.2, pfeat)
        X.append(mean + r.normal(0, win_sd, (wps, pfeat))); y += [lab[i]] * wps; g += [i] * wps
    return np.vstack(X), np.array(y), np.array(g)

mk = lambda: DET.GaussianLRT("pooled", ridge=1e-2)
Xc, yc, gc = sim_subjects(60, 40, 8, 0.9, 1.0, 0.6, seed=5)
res = CV.run_cv(mk, Xc, yc, gc, n_outer=6, n_inner=3, seed=0)
S = CV.summarize(res)
idx = rng.permutation(len(yc)); half = len(yc) // 2                      # WRONG on purpose: random window split
leaky = mk().fit(Xc[idx[:half]], yc[idx[:half]]).llr(Xc[idx[half:]])
a_leak = D.auc(leaky[yc[idx[half:]] == 0], leaky[yc[idx[half:]] == 1])
check("subject-wise CV is less optimistic than window-wise CV (leakage demo)", S["auc_win"] < a_leak - 0.02,
      f"subject-wise AUC {S['auc_win']:.3f}  <  leaky window-wise AUC {a_leak:.3f}")
aw, asub = CV.permutation_test(mk, Xc, yc, gc, n_perm=60, n_outer=6, seed=1)
check("permutation null AUC centred near 0.5 (no leakage in pipeline)", abs(aw.mean() - 0.5) < 0.05 and abs(asub.mean() - 0.5) < 0.05,
      f"null window AUC {aw.mean():.3f} (sd {aw.std():.3f}), subject AUC {asub.mean():.3f}")
pval = (1 + np.sum(aw >= S["auc_win"])) / (1 + len(aw))
check("true-label AUC significantly above the permutation null", pval < 0.05, f"AUC {S['auc_win']:.3f}, p={pval:.3f}")
ci = CV.bootstrap_auc(res, n_boot=300)
check("subject-level bootstrap CI excludes 0.5 and contains the point estimate",
      ci["auc_win_ci"][0] > 0.5 and ci["auc_win_ci"][0] <= S["auc_win"] <= ci["auc_win_ci"][1], f"AUC {S['auc_win']:.3f}, CI {ci['auc_win_ci']}")

# Neyman-Pearson calibration of the nested threshold: many independent units (no subject clustering) => P_F ~ alpha
Xn, yn, gn = sim_subjects(600, 2, 6, 0.8, 0.0, 1.0, seed=8)
resn = CV.run_cv(mk, Xn, yn, gn, n_outer=5, n_inner=4, seed=0, alphas=(0.05, 0.10))
Sn = CV.summarize(resn)
check("NP thresholds (nested) achieve target P_F when units are independent",
      abs(Sn["win_np05_PF"] - 0.05) < 0.025 and abs(Sn["win_np10_PF"] - 0.10) < 0.035,
      f"targets .05/.10, achieved {Sn['win_np05_PF']:.3f}/{Sn['win_np10_PF']:.3f}")
print(f"      (info) with strongly subject-clustered scores (60 subjects) window-level P_F at NP10 = {S['win_np10_PF']:.3f} "
      f"(effective sample size = #subjects, so it is noisy)")

print(f"\n{sum(PASS)}/{len(PASS)} checks passed")
sys.exit(0 if all(PASS) else 1)
