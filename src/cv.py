"""
Subject-wise nested cross-validation for detectors.

WHY subject-wise?  EEG windows from one recording are highly dependent (same electrodes, same brain,
same session).  Splitting WINDOWS at random lets the same person appear in training and test, which
inflates performance dramatically ("subject leakage").  We therefore split by SUBJECT.

WHY nested?  The threshold gamma of a Neyman-Pearson / min-Pe / minimax test is a function of the score
distribution under each hypothesis.  Estimating it on the test subjects (or on training scores of a model
that has seen those same windows) would be optimistic.  So for every outer fold:
    1. inner subject-wise CV *inside the training subjects* produces honest out-of-fold scores;
    2. thresholds are read off those inner scores;
    3. the model is refit on all training subjects and scores the held-out subjects, which are
       compared to the thresholds from step 2.
Test subjects never influence either the model or the threshold.
"""
import numpy as np
import decision as D


def _subject_index(groups):
    subj, inv = np.unique(groups, return_inverse=True)
    return subj, inv


def make_folds(y, groups, n_splits=5, seed=0):
    """Class-stratified subject-wise folds.  n_splits=None -> leave-one-subject-out."""
    rng = np.random.default_rng(seed)
    subj, inv = _subject_index(groups)
    ys = np.array([y[inv == i][0] for i in range(len(subj))])
    if n_splits is None or n_splits >= len(subj):
        assign = np.arange(len(subj))
    else:
        assign = np.empty(len(subj), dtype=int)
        offset = 0
        for c in (0, 1):
            idx = rng.permutation(np.flatnonzero(ys == c))
            assign[idx] = (np.arange(len(idx)) + offset) % n_splits
            offset += len(idx)
    folds = []
    for f in np.unique(assign):
        test_subj = assign[inv] == f
        folds.append((~test_subj, test_subj))
    return folds


def subject_means(score, groups):
    subj, inv = _subject_index(groups)
    return subj, np.bincount(inv, weights=score) / np.bincount(inv)


def _thresholds(s0, s1, alphas, p1):
    t = {"bayes": D.bayes_log_eta(p1),                 # theoretical: needs no data
         "minpe": D.thr_minpe(s0, s1, p1),
         "eer": D.thr_eer(s0, s1)}
    for a in alphas:
        t[f"np{int(round(a * 100)):02d}"] = D.thr_np(s0, a)
    return t


def _inner_oof(make_det, X, y, groups, k, seed):
    """Honest out-of-fold scores for the training subjects (subject-wise k-fold)."""
    oof = np.full(len(y), np.nan)
    for tr, te in make_folds(y, groups, k, seed):
        det = make_det().fit(X[tr], y[tr], groups[tr])
        oof[te] = det.llr(X[te])
    return oof


def run_cv(make_det, X, y, groups, n_outer=5, n_inner=4, seed=0, alphas=(0.05, 0.10), p1=0.5,
           with_thresholds=True):
    y = np.asarray(y)
    groups = np.asarray(groups)
    score = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    win_thr, subj_thr = [], []
    for fi, (tr, te) in enumerate(make_folds(y, groups, n_outer, seed)):
        det = make_det().fit(X[tr], y[tr], groups[tr])
        score[te] = det.llr(X[te])
        fold_id[te] = fi
        if with_thresholds:
            ytr, gtr = y[tr], groups[tr]
            sub, inv = _subject_index(gtr)
            ys = np.array([ytr[inv == i][0] for i in range(len(sub))])
            k = int(min(n_inner, (ys == 0).sum(), (ys == 1).sum()))
            if k >= 2:
                oof = _inner_oof(make_det, X[tr], ytr, gtr, k, seed + 1 + fi)
            else:                                           # too few subjects: fall back (optimistic, flagged)
                oof = det.llr(X[tr])
            win_thr.append(_thresholds(oof[ytr == 0], oof[ytr == 1], alphas, p1))
            _, sm = subject_means(oof, gtr)
            subj_thr.append(_thresholds(sm[ys == 0], sm[ys == 1], alphas, p1))
        else:
            win_thr.append(None)
            subj_thr.append(None)
    return dict(score=score, fold=fold_id, win_thr=win_thr, subj_thr=subj_thr, y=y, groups=groups)


def summarize(res, alphas=(0.05, 0.10)):
    y, g, s, fold = res["y"], res["groups"], res["score"], res["fold"]
    out = {}
    # ---- window level ----------------------------------------------------------------------------------
    out["auc_win"] = D.auc(s[y == 0], s[y == 1])
    fa = [D.auc(s[(fold == f) & (y == 0)], s[(fold == f) & (y == 1)]) for f in np.unique(fold)]
    fa = [a for a in fa if not np.isnan(a)]        # undefined when a fold holds one class only (e.g. leave-one-subject-out)
    out["auc_win_fold_mean"], out["auc_win_fold_sd"] = (float(np.mean(fa)), float(np.std(fa))) if fa else (np.nan, np.nan)
    # ---- subject level (mean LLR over the subject's windows = LRT over the whole recording) -----------------
    subj, sm = subject_means(s, g)
    ys = np.array([y[g == u][0] for u in subj])
    sf = np.array([fold[g == u][0] for u in subj])
    out["auc_subj"] = D.auc(sm[ys == 0], sm[ys == 1])
    out["n_subj"] = (int((ys == 0).sum()), int((ys == 1).sum()))
    # ---- operating points chosen by each criterion (thresholds from inner folds only) -----------------------
    if res["win_thr"][0] is not None:
        crits = list(res["win_thr"][0].keys())
        for c in crits:
            dec_w = np.array([s[i] > res["win_thr"][fold[i]][c] for i in range(len(s))])
            PF, PD = dec_w[y == 0].mean(), dec_w[y == 1].mean()
            out[f"win_{c}_PF"], out[f"win_{c}_PD"] = float(PF), float(PD)
            out[f"win_{c}_BA"] = D.balanced_acc(PF, PD)
            dec_s = np.array([sm[j] > res["subj_thr"][sf[j]][c] for j in range(len(sm))])
            PFs, PDs = dec_s[ys == 0].mean(), dec_s[ys == 1].mean()
            out[f"subj_{c}_PF"], out[f"subj_{c}_PD"] = float(PFs), float(PDs)
            out[f"subj_{c}_BA"] = D.balanced_acc(PFs, PDs)
    out["_subj"] = dict(subj=subj, mean_score=sm, y=ys, fold=sf)
    return out


def bootstrap_auc(res, n_boot=500, seed=0):
    """Percentile CI of the AUCs, resampling SUBJECTS (the independent units) with replacement within class."""
    rng = np.random.default_rng(seed)
    y, g, s = res["y"], res["groups"], res["score"]
    subj, inv = _subject_index(g)
    ys = np.array([y[inv == i][0] for i in range(len(subj))])
    per = [s[inv == i] for i in range(len(subj))]
    means = np.array([p.mean() for p in per])
    aw, asub = [], []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(np.flatnonzero(ys == c), (ys == c).sum()) for c in (0, 1)])
        s0 = np.concatenate([per[i] for i in pick if ys[i] == 0])
        s1 = np.concatenate([per[i] for i in pick if ys[i] == 1])
        aw.append(D.auc(s0, s1))
        asub.append(D.auc(means[pick][ys[pick] == 0], means[pick][ys[pick] == 1]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return dict(auc_win_ci=q(aw), auc_subj_ci=q(asub))


def permutation_test(make_det, X, y, groups, n_perm=100, n_outer=5, seed=0):
    """
    Null distribution of the AUCs when subject labels carry no information: shuffle labels across SUBJECTS
    (keeping the class sizes), then re-run the ENTIRE pipeline (including any feature selection).
    """
    rng = np.random.default_rng(seed)
    subj, inv = _subject_index(groups)
    ys = np.array([y[inv == i][0] for i in range(len(subj))])
    aw, asub = [], []
    for p in range(n_perm):
        yp_s = rng.permutation(ys)
        yp = yp_s[inv]
        res = run_cv(make_det, X, yp, groups, n_outer=n_outer, seed=seed + p, with_thresholds=False)
        S = summarize(res)
        aw.append(S["auc_win"])
        asub.append(S["auc_subj"])
    return np.array(aw), np.array(asub)
