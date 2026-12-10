#!/usr/bin/env python3

import argparse, json, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import data_io, pipeline, analysis, cv as CV
import detectors as DET
from preprocess import PreprocConfig

PRIMARY_FAMILY = "corr_5bands"
PRIMARY_NAME = "Gauss-linear (pooled K, Sec 2.6.1)"
QUAD_NAME = "Gauss-quadratic (K0!=K1, Sec 2.6)"
CRITERIA = ["bayes", "minpe", "eer", "np05", "np10"]


def parse():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data_dir", default="/Users/uttammarkad/Desktop/iitmandieegs_max")
    a.add_argument("--out", default="results")
    a.add_argument("--manifest", default=None, help="CSV with columns file,label[,subject]")
    a.add_argument("--healthy_regex", default=data_io.HEALTHY_RE)
    a.add_argument("--epileptic_regex", default=data_io.EPILEPTIC_RE)
    a.add_argument("--subject_regex", default=None, help="regex (first group) on file stem giving the subject id")
    a.add_argument("--inspect", action="store_true", help="print dataset summary and exit")
    # preprocessing
    a.add_argument("--fs", type=float, default=128.0, help="target sampling rate")
    a.add_argument("--win", type=float, default=10.0, help="window length (s)")
    a.add_argument("--step", type=float, default=None, help="window step (s); default = non-overlapping")
    a.add_argument("--reference", default="none", choices=["none", "car"])
    a.add_argument("--reject_uv", type=float, default=500.0)
    a.add_argument("--channels", default=None, help="comma separated canonical channel names")
    a.add_argument("--max_win_per_subject", type=int, default=None)
    # evaluation
    a.add_argument("--n_outer", type=int, default=5, help="outer subject-wise folds (0 = leave-one-subject-out)")
    a.add_argument("--n_inner", type=int, default=4)
    a.add_argument("--top_k", type=int, default=20, help="features kept by subject-level t^2 ranking")
    a.add_argument("--n_boot", type=int, default=1000)
    a.add_argument("--n_perm", type=int, default=100, help="permutation-test repetitions for the primary detector (0=skip)")
    a.add_argument("--ablate", action="store_true", help="also vary window length and reference")
    a.add_argument("--seed", type=int, default=0)
    return a.parse_args()

def inspect_dataset(df, out):
    hdr = pipeline.header_summary(df)
    hdr.to_csv(out / "dataset_summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print("\n=== FILES ===")
    print(hdr.to_string(index=False))
    g = hdr.groupby("label")
    print("\n=== PER CLASS (0=healthy, 1=epileptic) ===")
    print(g.agg(files=("file", "count"), subjects=("subject", "nunique"), minutes_median=("minutes", "median"),
                minutes_total=("minutes", "sum"), fs_values=("fs", lambda s: sorted(set(s))),
                channels=("n_eeg_channels", lambda s: sorted(set(s)))).to_string())
    warns = []
    fs0, fs1 = set(hdr[hdr.label == 0].fs), set(hdr[hdr.label == 1].fs)
    if fs0 != fs1:
        warns.append(f"sampling rates differ between classes ({sorted(fs0)} vs {sorted(fs1)}): a detector could pick up the "
                     "recording system instead of the disease. Everything is resampled to one rate, but check for other "
                     "acquisition differences (filters, montage, amplifier).")
    c0, c1 = set(hdr[hdr.label == 0].n_eeg_channels), set(hdr[hdr.label == 1].n_eeg_channels)
    if c0 != c1:
        warns.append(f"channel counts differ between classes ({sorted(c0)} vs {sorted(c1)}).")
    m0, m1 = hdr[hdr.label == 0].minutes.median(), hdr[hdr.label == 1].minutes.median()
    if max(m0, m1) / max(min(m0, m1), 1e-9) > 2:
        warns.append(f"median recording length differs >2x between classes ({m0:.1f} vs {m1:.1f} min).")
    if hdr.subject.nunique() == len(hdr) and len(hdr) > 0:
        warns.append("each file is treated as a different subject. If several files belong to the same person, pass "
                     "--manifest with a 'subject' column or --subject_regex, otherwise cross-validation will leak.")
    n_s = hdr.groupby("label").subject.nunique()
    if (n_s < 8).any():
        warns.append(f"only {n_s.to_dict()} subjects per class: AUC confidence intervals will be wide (sd ~0.1+).")
    print("\n=== WARNINGS ===" if warns else "\n(no dataset warnings)")
    for w in warns:
        print(" -", w)
    return hdr, warns


def evaluate_grid(vec, cov, slices, y, g, C, args, n_outer):
    results, rows = {}, []
    k = args.top_k

    def vec_dets(dim):
        kk = min(k, dim)
        return {
            "Gauss-linear (pooled K, Sec 2.6.1)": lambda: DET.GaussianLRT("pooled", top_k=kk),
            QUAD_NAME: lambda: DET.GaussianLRT("full", top_k=kk),
            "Gauss-diagonal (independent)": lambda: DET.GaussianLRT("diag", top_k=kk),
            "KDE-naive (nonparametric marginals)": lambda: DET.NaiveKDELRT(top_k=kk),
        }

    jobs = []
    for fam, X in vec.items():
        if fam == "all_vec":
            continue
        for name, mk in vec_dets(X.shape[1]).items():
            jobs.append((fam, name, X, mk))
    for fam, X in cov.items():
        jobs.append((fam, "Cov-GLRT unknown scale (Sec 2.5+2.6.2)", X, lambda: DET.CovGLRT(C, "glrt")))
        jobs.append((fam, "Cov-quadratic known scale (eq. 390)", X, lambda: DET.CovGLRT(C, "known")))
    # joint vs fused feature groups
    Xall = vec["all_vec"]
    jobs.append(("all_vec", "Gauss-quadratic joint (selected from all groups)", Xall, lambda: DET.GaussianLRT("full", top_k=k)))
    jobs.append(("all_vec", "Fusion: sum of per-group Gauss-quadratic LLRs", Xall,
                 lambda: DET.SumFusion([(sl, (lambda kk=min(k, Xall[:, sl].shape[1]): DET.GaussianLRT("full", top_k=kk)))
                                        for sl in slices.values()])))
    five = [b for b in (str(x) for x in args._bands) if b != "broad"]
    Xcov5 = np.concatenate([cov[f"cov_{b}"] for b in five], axis=1)
    cs = [slice(i * C * C, (i + 1) * C * C) for i in range(len(five))]
    jobs.append(("cov_5bands", "Fusion: sum of per-band Cov-GLRT LLRs", Xcov5,
                 lambda: DET.SumFusion([(s_, (lambda: DET.CovGLRT(C, "glrt"))) for s_ in cs])))

    t0 = time.time()
    for i, (fam, name, X, mk) in enumerate(jobs):
        res = CV.run_cv(mk, X, y, g, n_outer=n_outer, n_inner=args.n_inner, seed=args.seed)
        S = CV.summarize(res)
        results[(fam, name)] = (res, S)
        row = dict(feature_family=fam, detector=name, AUC_window=S["auc_win"], AUC_subject=S["auc_subj"],
                   AUC_fold_mean=S["auc_win_fold_mean"], AUC_fold_sd=S["auc_win_fold_sd"])
        for c in CRITERIA:
            row[f"subj_{c}_BA"] = S[f"subj_{c}_BA"]
            row[f"win_{c}_BA"] = S[f"win_{c}_BA"]
        rows.append(row)
        print(f"  [{i + 1:2d}/{len(jobs)}] {fam:12s} | {name:48s} AUC win {S['auc_win']:.3f}  subj {S['auc_subj']:.3f}"
              f"   ({time.time() - t0:.0f}s)")
    return results, pd.DataFrame(rows)


def main():
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = data_io.discover(args.data_dir, args.manifest, args.healthy_regex, args.epileptic_regex, args.subject_regex)
    hdr, warns = inspect_dataset(df, out)
    if args.inspect:
        return

    cfg = PreprocConfig(fs_target=args.fs, win_sec=args.win, step_sec=args.step, reference=args.reference,
                        reject_uv=args.reject_uv, max_win_per_subject=args.max_win_per_subject, seed=args.seed,
                        channels=tuple(args.channels.split(",")) if args.channels else None)
    print("\n=== FEATURE EXTRACTION ===")
    F, cfg = pipeline.extract_all(df, cfg, out / "cache")
    args._bands = list(F["bands"])
    y, g = F["label"], F["subject"]
    C = len(F["channels"])
    subj = pd.DataFrame({"subject": g, "label": y}).groupby("subject").agg(label=("label", "first"), windows=("label", "size"))
    subj.to_csv(out / "windows_per_subject.csv")
    n_sub = subj.groupby("label").size()
    print(f"\nwindows: {len(y)} (healthy {int((y == 0).sum())}, epileptic {int((y == 1).sum())});  subjects: {n_sub.to_dict()};"
          f"  channels: {C};  window {cfg.win_sec}s @ {cfg.fs_target} Hz;  bands: {list(F['bands'])}")
    min_cls = int(n_sub.min())
    n_outer = None if args.n_outer == 0 else min(args.n_outer, min_cls)
    if min_cls < 3:
        print("[warn] fewer than 3 subjects in a class: cross-validated numbers are not trustworthy")
    json.dump(dict(args={k: v for k, v in vars(args).items() if not k.startswith("_")}, preprocess=asdict(cfg),
                   n_subjects=n_sub.to_dict(), n_outer=n_outer), open(out / "config.json", "w"), indent=2, default=str)

    vec, cov, slices = pipeline.build_families(F)

    # ---------------- exploration ----------------------------------------------------------------------------
    print("\n=== EXPLORATION ===")
    analysis.plot_connectivity(F, out)
    neff = analysis.neff_table(F, cfg.win_sec)
    neff.to_csv(out / "effective_sample_size.csv", index=False)
    print(neff.round(4).to_string(index=False))

    # ---------------- detector grid ---------------------------------------------------------------------------
    print("\n=== DETECTOR GRID (subject-wise nested CV) ===")
    results, table = evaluate_grid(vec, cov, slices, y, g, C, args, n_outer)
    table = table.sort_values("AUC_subject", ascending=False).reset_index(drop=True)
    table.to_csv(out / "grid_results.csv", index=False)

    # ---------------- primary detector: inference ---------------------------------------------------------------
    pres, pS = results[(PRIMARY_FAMILY, PRIMARY_NAME)]
    ci = CV.bootstrap_auc(pres, n_boot=args.n_boot, seed=args.seed)
    print(f"\nPRIMARY ({PRIMARY_FAMILY} + {PRIMARY_NAME}): window AUC {pS['auc_win']:.3f} {np.round(ci['auc_win_ci'], 3)},"
          f" subject AUC {pS['auc_subj']:.3f} {np.round(ci['auc_subj_ci'], 3)}")
    perm_p = {}
    if args.n_perm > 0:
        print(f"permutation test ({args.n_perm} shuffles of subject labels, full pipeline re-run each time) ...")
        mk = lambda: DET.GaussianLRT("pooled", top_k=min(args.top_k, vec[PRIMARY_FAMILY].shape[1]))
        aw, asub = CV.permutation_test(mk, vec[PRIMARY_FAMILY], y, g, n_perm=args.n_perm, n_outer=n_outer, seed=args.seed + 100)
        perm_p = dict(p_window=(1 + np.sum(aw >= pS["auc_win"])) / (1 + len(aw)),
                      p_subject=(1 + np.sum(asub >= pS["auc_subj"])) / (1 + len(asub)),
                      null_mean_window=float(aw.mean()), null_sd_window=float(aw.std()))
        analysis.plot_perm(aw, asub, pS["auc_win"], pS["auc_subj"], out)
        print("  ", {k: round(float(v), 4) for k, v in perm_p.items()})

    # ---------------- figures ------------------------------------------------------------------------------------
    top = [(r.feature_family, r.detector) for r in table.head(4).itertuples()]
    names = {f"PRIMARY {PRIMARY_FAMILY}": (pres, pS)}
    for key in top:
        if key != (PRIMARY_FAMILY, PRIMARY_NAME):
            names[f"{key[0]} | {key[1][:28]}"] = results[key]
    analysis.plot_roc(names, list(names), out)
    analysis.plot_ranking(table, out)
    analysis.plot_llr(pres, pS, out, f"PRIMARY detector: {PRIMARY_FAMILY} / {PRIMARY_NAME}")

    # ---------------- sensitivity: number of features kept --------------------------------------------------------
    print("\n=== SENSITIVITY: top-k feature selection (primary family) ===")
    dim = vec[PRIMARY_FAMILY].shape[1]
    ks = [k_ for k_ in (2, 5, 10, 20, 40, 80, 160) if k_ <= dim]
    sweep = {"quadratic (K0!=K1)": [], "linear (pooled K)": []}
    for k_ in ks:
        for lab, cov_t in (("quadratic (K0!=K1)", "full"), ("linear (pooled K)", "pooled")):
            r_ = CV.run_cv(lambda: DET.GaussianLRT(cov_t, top_k=k_), vec[PRIMARY_FAMILY], y, g, n_outer=n_outer, seed=args.seed,
                           with_thresholds=False)
            sweep[lab].append(CV.summarize(r_)["auc_subj"])
        print(f"  k={k_:3d}  subject AUC  quadratic {sweep['quadratic (K0!=K1)'][-1]:.3f}   linear {sweep['linear (pooled K)'][-1]:.3f}")
    analysis.plot_line(ks, list(sweep.values()), list(sweep), "features kept (k)", "subject-level AUC",
                       "Sensitivity to feature selection", out, "fig5_topk_sweep.png")
    pd.DataFrame(sweep, index=ks).to_csv(out / "topk_sweep.csv")

    # ---------------- sensitivity: from quadratic (Sec 2.6) to linear (Sec 2.6.1) -------------------------------------
    print("\n=== SENSITIVITY: quadratic -> linear detector (covariance shrinkage lambda) ===")
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    sh = []
    for lam in lams:
        r_ = CV.run_cv(lambda: DET.GaussianLRT("full", top_k=min(args.top_k, dim), shrink=lam), vec[PRIMARY_FAMILY], y, g,
                       n_outer=n_outer, seed=args.seed, with_thresholds=False)
        S_ = CV.summarize(r_)
        sh.append((S_["auc_win"], S_["auc_subj"]))
        print(f"  lambda={lam:4.2f}  window AUC {S_['auc_win']:.3f}  subject AUC {S_['auc_subj']:.3f}")
    analysis.plot_line(lams, [[a for a, _ in sh], [b for _, b in sh]], ["window AUC", "subject AUC"],
                       "shrinkage lambda  (0 = quadratic, K0!=K1;  1 = linear, K0=K1)", "AUC",
                       "Quadratic vs linear Gaussian detector", out, "fig5b_shrinkage.png")
    pd.DataFrame(sh, index=lams, columns=["AUC_window", "AUC_subject"]).to_csv(out / "shrinkage_sweep.csv")

    # ---------------- performance bounds ------------------------------------------------------------------------------
    print("\n=== BOUNDS (Sec. 2.7) ===")
    bt = analysis.bounds_table(vec, y, g, [(PRIMARY_FAMILY, args.top_k, "full"), (PRIMARY_FAMILY, args.top_k, "pooled"),
                                           ("bp_rel", args.top_k, "full"), ("temporal", args.top_k, "full")])
    bt["empirical_window_Pe_bayes_CV"] = [
        0.5 * ((results[(f, QUAD_NAME if c == "full" else PRIMARY_NAME)][1][f"win_bayes_PF"])
               + (1 - results[(f, QUAD_NAME if c == "full" else PRIMARY_NAME)][1][f"win_bayes_PD"]))
        for f, c in zip(bt.family, bt["cov"])]
    bt.to_csv(out / "bounds.csv", index=False)
    print(bt.round(4).to_string(index=False))

    # ---------------- ablation ---------------------------------------------------------------------------------------------
    abl = None
    if args.ablate:
        print("\n=== ABLATION (primary detector) ===")
        rows = []
        for ref in ("none", "car"):
            for w in (5.0, 10.0, 20.0, 30.0):
                c2 = PreprocConfig(**{**asdict(cfg), "win_sec": w, "reference": ref, "step_sec": None})
                F2, c2 = pipeline.extract_all(df, c2, out / "cache", verbose=False)
                v2, _, _ = pipeline.build_families(F2)
                r_ = CV.run_cv(lambda: DET.GaussianLRT("pooled", top_k=min(args.top_k, v2[PRIMARY_FAMILY].shape[1])),
                               v2[PRIMARY_FAMILY], F2["label"], F2["subject"], n_outer=n_outer, seed=args.seed, with_thresholds=False)
                S_ = CV.summarize(r_)
                rows.append(dict(reference=ref, window_s=w, windows=len(F2["label"]), AUC_window=S_["auc_win"], AUC_subject=S_["auc_subj"]))
                print(f"  ref={ref:4s} win={w:4.0f}s  windows={len(F2['label']):6d}  AUC win {S_['auc_win']:.3f} subj {S_['auc_subj']:.3f}")
        abl = pd.DataFrame(rows)
        abl.to_csv(out / "ablation.csv", index=False)
        analysis.plot_line(sorted(abl.window_s.unique()),
                           [abl[abl.reference == r].sort_values("window_s").AUC_subject.values for r in ("none", "car")],
                           ["reference: none", "reference: CAR"], "window length (s)", "subject-level AUC",
                           "Ablation: window length / reference", out, "fig7_ablation.png")

    write_report(out, args, cfg, hdr, warns, subj, n_sub, n_outer, table, pS, ci, perm_p, bt, neff, abl)
    print(f"\nDone. See {out}/RESULTS.md and the figures in {out}/")


def write_report(out, args, cfg, hdr, warns, subj, n_sub, n_outer, table, pS, ci, perm_p, bt, neff, abl):
    md = analysis.md_table
    L = []
    L.append("# Auto-generated results\n")
    L.append(f"Subjects: {n_sub.to_dict()} (0=healthy, 1=epileptic). Windows: {int(subj.windows.sum())}. "
             f"Window {cfg.win_sec}s, fs {cfg.fs_target} Hz, reference `{cfg.reference}`, "
             f"{'leave-one-subject-out' if n_outer is None else str(n_outer) + '-fold subject-wise'} outer CV, "
             f"{args.n_inner}-fold inner CV for thresholds.\n")
    if warns:
        L.append("**Dataset warnings**\n" + "\n".join(f"- {w}" for w in warns) + "\n")
    L.append("## Primary (pre-specified) detector\n")
    L.append(f"Correlation-matrix feature (Fisher z, 5 bands) + general-Gaussian LRT with a common covariance matrix (Sec. 2.6.1, linear detector), "
             f"top-{args.top_k} features by subject-level t^2 (inside each training fold).\n")
    L.append(f"- Window-level AUC {pS['auc_win']:.3f} (95% subject-bootstrap CI {ci['auc_win_ci'][0]:.3f}-{ci['auc_win_ci'][1]:.3f})")
    L.append(f"- Subject-level AUC {pS['auc_subj']:.3f} (95% CI {ci['auc_subj_ci'][0]:.3f}-{ci['auc_subj_ci'][1]:.3f})")
    if perm_p:
        L.append(f"- Permutation p-values: window {perm_p['p_window']:.3f}, subject {perm_p['p_subject']:.3f} "
                 f"(null window AUC {perm_p['null_mean_window']:.3f} +- {perm_p['null_sd_window']:.3f})")
    L.append("\n### Operating points (thresholds from inner folds only)\n")
    rows = []
    for lvl in ("subj", "win"):
        for c in CRITERIA:
            rows.append(dict(level="subject" if lvl == "subj" else "window", criterion=c, P_F=pS[f"{lvl}_{c}_PF"],
                             P_D=pS[f"{lvl}_{c}_PD"], balanced_acc=pS[f"{lvl}_{c}_BA"]))
    L.append(md(pd.DataFrame(rows)))
    L.append("\n## All detectors (exploratory; sorted by subject-level AUC)\n")
    L.append("Reminder: picking the best of many configurations is optimistically biased; the primary detector above was fixed in advance.\n")
    L.append(md(table[["feature_family", "detector", "AUC_window", "AUC_fold_mean", "AUC_subject", "AUC_fold_sd"]].head(25)))
    L.append("\n## Performance bounds vs cross-validated error (Sec. 2.7)\n")
    L.append(md(bt))
    L.append("\n## Effective sample size of the correlation estimates (Sec. 2.4, CRB)\n")
    L.append(md(neff))
    if abl is not None:
        L.append("\n## Ablation\n")
        L.append(md(abl))
    L.append("\n## Figures\n- fig1_connectivity.png, fig2_roc.png, fig3_ranking.png, fig4_llr_distributions.png, fig5_topk_sweep.png, fig5b_shrinkage.png"
             + (", fig6_permutation.png" if perm_p else "") + (", fig7_ablation.png" if abl is not None else "") + "\n")
    (out / "RESULTS.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
