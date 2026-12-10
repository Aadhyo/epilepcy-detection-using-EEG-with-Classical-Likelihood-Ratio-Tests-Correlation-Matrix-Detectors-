"""Exploratory analysis, estimation-theory diagnostics and figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import decision as D
import detectors as DET
import bounds as B
from preprocess import BANDS


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def vec_to_mat(v, C, diag=0.0):
    M = np.full((C, C), diag)
    iu = np.triu_indices(C, 1)
    M[iu] = v
    return M + M.T - np.diag(np.diag(M))


def subject_mean_z(F, bi):
    """Per-subject mean Fisher-z vector for band index bi -> (subjects, labels, matrix)."""
    subj = np.unique(F["subject"])
    M = np.stack([F["Z"][F["subject"] == s, bi].mean(0) for s in subj])
    ys = np.array([F["label"][F["subject"] == s][0] for s in subj])
    return subj, ys, M


# ---------------------------------------------------------------------------------------------
def plot_connectivity(F, outdir):
    """Class-mean correlation matrices and a subject-level Welch-t map for every band."""
    bands = [str(b) for b in F["bands"]]
    ch = [str(c) for c in F["channels"]]
    C = len(ch)
    five = [b for b in bands if b != "broad"]
    fig, ax = plt.subplots(3, len(five), figsize=(3.4 * len(five), 9.6))
    ax = np.atleast_2d(ax).reshape(3, -1)
    tmaps = {}
    for j, b in enumerate(five):
        bi = bands.index(b)
        _, ys, M = subject_mean_z(F, bi)
        m0, m1 = M[ys == 0].mean(0), M[ys == 1].mean(0)
        v0, v1 = M[ys == 0].var(0, ddof=1) / (ys == 0).sum(), M[ys == 1].var(0, ddof=1) / (ys == 1).sum()
        t = (m1 - m0) / np.sqrt(v0 + v1 + 1e-12)
        tmaps[b] = t
        for r, (mat, title, cmap, lim) in enumerate([
                (np.tanh(vec_to_mat(m0, C, 1e-9 + 0.0)), f"{b}: healthy mean r", "RdBu_r", (-1, 1)),
                (np.tanh(vec_to_mat(m1, C, 0.0)), f"{b}: epileptic mean r", "RdBu_r", (-1, 1)),
                (vec_to_mat(t, C), f"{b}: subject-level Welch t (E - H)", "coolwarm", (-5, 5))]):
            im = ax[r, j].imshow(mat, cmap=cmap, vmin=lim[0], vmax=lim[1])
            ax[r, j].set_title(title, fontsize=9)
            ax[r, j].set_xticks(range(C)); ax[r, j].set_yticks(range(C))
            ax[r, j].set_xticklabels(ch, rotation=90, fontsize=5); ax[r, j].set_yticklabels(ch, fontsize=5)
        plt.colorbar(im, ax=ax[2, j], fraction=0.046)
    fig.suptitle("Class-mean correlation matrices (rows 1-2) and subject-level Welch t-maps (row 3); diagonal shown as 0", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(outdir) / "fig1_connectivity.png", dpi=130)
    plt.close(fig)
    return tmaps


def neff_table(F, win_sec):
    """
    Estimation-theory diagnostic (Sec. 2.4.2, Cramer-Rao bound).
    For a correlation rho estimated from N independent Gaussian samples, z = atanh(r) has Var = 1/(N-3).
    Within one subject, windows are repeated measurements of (approximately) the same rho, so the empirical
    within-subject variance of z across windows tells us the EFFECTIVE number of independent samples:
        N_eff = 1 / Var_within(z) + 3.
    Compare with the Nyquist count for a band-limited process, N_nominal = 2 * bandwidth * window_length.
    N_eff < N_nominal means extra variance from non-stationarity (the CRB assumes a fixed rho).
    """
    bands = [str(b) for b in F["bands"]]
    subj = np.unique(F["subject"])
    rows = []
    for bi, b in enumerate(bands):
        vs = []
        for s in subj:
            Z = F["Z"][F["subject"] == s, bi]
            if len(Z) >= 5:
                vs.append(Z.var(axis=0, ddof=1).mean())
        if not vs:
            continue
        v = float(np.mean(vs))
        lo, hi = BANDS[b]
        nom = 2 * (hi - lo) * win_sec
        rows.append(dict(band=b, bandwidth_Hz=hi - lo, var_z_within_subject=v, N_eff=1 / v + 3, N_nominal=nom,
                         CRB_sd_z=1 / np.sqrt(max(nom - 3, 1)), empirical_sd_z=np.sqrt(v)))
    return pd.DataFrame(rows)


def bounds_table(vec, y, groups, cfg_list):
    """Model-based predicted error (Chernoff/Bhattacharyya) from the Gaussian detector fitted on ALL data
    (descriptive, in-sample) so it can be compared with the cross-validated empirical error."""
    rows = []
    for fam, k, cov in cfg_list:
        det = DET.GaussianLRT(cov, top_k=k).fit(vec[fam], y, groups)
        m0, K0, m1, K1 = det.params()
        ch = B.chernoff_gaussian(m0, K0, m1, K1)
        rows.append(dict(family=fam, k=k, cov=cov, d2=det.d2, s_star=ch["s_star"],
                         Pe_Chernoff=ch["pe_chernoff"], Pe_Bhattacharyya=ch["pe_bhattacharyya"],
                         Pe_if_equal_cov_Q_d_over_2=B.pe_equal_cov(det.d2)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def plot_roc(results, names, outdir, fname="fig2_roc.png"):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for lvl, a in zip(("window", "subject"), ax):
        for n in names:
            res, S = results[n]
            y, s = res["y"], res["score"]
            if lvl == "window":
                s0, s1 = s[y == 0], s[y == 1]
                auc = S["auc_win"]
            else:
                sj = S["_subj"]
                s0, s1 = sj["mean_score"][sj["y"] == 0], sj["mean_score"][sj["y"] == 1]
                auc = S["auc_subj"]
            PF, PD = D.roc_curve(s0, s1)
            a.plot(PF, PD, label=f"{n} (AUC {auc:.2f})")
        a.plot([0, 1], [0, 1], "k:", lw=1)
        a.set_xlabel("P_F  (healthy flagged as epileptic)"); a.set_ylabel("P_D  (epileptic detected)")
        a.set_title(f"Receiver operating characteristic - {lvl} level (out-of-subject)")
        a.legend(fontsize=7, loc="lower right"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(outdir) / fname, dpi=130); plt.close(fig)


def plot_ranking(df, outdir, top=25):
    d = df.sort_values("AUC_subject", ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(d) + 1.5))
    yy = np.arange(len(d))
    ax.barh(yy + 0.2, d["AUC_subject"], 0.4, label="subject-level AUC")
    ax.barh(yy - 0.2, d["AUC_window"], 0.4, label="window-level AUC")
    ax.set_yticks(yy); ax.set_yticklabels(d["feature_family"] + " | " + d["detector"], fontsize=7)
    ax.axvline(0.5, color="k", ls=":"); ax.set_xlim(0.3, 1.0); ax.legend(fontsize=8)
    ax.set_xlabel("AUC (subject-wise nested cross-validation)")
    fig.tight_layout(); fig.savefig(Path(outdir) / "fig3_ranking.png", dpi=130); plt.close(fig)


def plot_llr(res, S, outdir, title, fname="fig4_llr_distributions.png"):
    y, s = res["y"], res["score"]
    sj = S["_subj"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lo, hi = np.percentile(s, [0.5, 99.5])
    bins = np.linspace(lo, hi, 60)
    ax[0].hist(s[y == 0], bins, alpha=.55, density=True, label="healthy (H0)")
    ax[0].hist(s[y == 1], bins, alpha=.55, density=True, label="epileptic (H1)")
    thr_bayes = res["win_thr"][0]["bayes"] if res["win_thr"][0] else 0.0
    ax[0].axvline(thr_bayes, color="k", ls="--", label="Bayes gamma = ln eta")
    if res["win_thr"][0] and "np10" in res["win_thr"][0]:
        ax[0].axvline(np.mean([w["np10"] for w in res["win_thr"]]), color="r", ls="--", label="NP (P_F=0.10), mean over folds")
    ax[0].set_xlabel("ln Lambda(window)"); ax[0].set_title("Window-level log-likelihood ratio")
    ax[0].legend(fontsize=8)
    rng = np.random.default_rng(0)
    for c, col in ((0, "C0"), (1, "C1")):
        m = sj["mean_score"][sj["y"] == c]
        ax[1].scatter(m, c + rng.uniform(-.12, .12, len(m)), c=col, s=35, alpha=.8)
    ax[1].axvline(thr_bayes, color="k", ls="--")
    ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["healthy", "epileptic"])
    ax[1].set_xlabel("mean ln Lambda over the subject's windows"); ax[1].set_title("Subject-level statistic")
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    fig.savefig(Path(outdir) / fname, dpi=130); plt.close(fig)


def plot_perm(aw, asub, obs_w, obs_s, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, null, obs, t in ((ax[0], aw, obs_w, "window-level AUC"), (ax[1], asub, obs_s, "subject-level AUC")):
        a.hist(null, 20, color="gray", alpha=.7, label="null (shuffled subject labels)")
        a.axvline(obs, color="r", lw=2, label=f"observed {obs:.3f}")
        p = (1 + np.sum(null >= obs)) / (1 + len(null))
        a.set_title(f"{t}: permutation p = {p:.3f}"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(outdir) / "fig6_permutation.png", dpi=130); plt.close(fig)


def plot_line(xs, ys, labels, xlabel, ylabel, title, outdir, fname, errs=None):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (y, l) in enumerate(zip(ys, labels)):
        ax.plot(xs, y, "o-", label=l)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(outdir) / fname, dpi=130); plt.close(fig)
