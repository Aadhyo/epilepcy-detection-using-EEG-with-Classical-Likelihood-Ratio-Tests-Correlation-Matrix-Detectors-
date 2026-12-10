# Auto-generated results

Subjects: {0: 98, 1: 99} (0=healthy, 1=epileptic). Windows: 148325. Window 10.0s, fs 125.0 Hz, reference `none`, 5-fold subject-wise outer CV, 4-fold inner CV for thresholds.

**Dataset warnings**
- sampling rates differ between classes ([125.0, 200.0, 250.0, 500.0] vs [125.0, 200.0, 250.0, 256.0, 500.0]): a detector could pick up the recording system instead of the disease. Everything is resampled to one rate, but check for other acquisition differences (filters, montage, amplifier).
- channel counts differ between classes ([22, 36, 43] vs [22, 30, 36, 43]).
- each file is treated as a different subject. If several files belong to the same person, pass --manifest with a 'subject' column or --subject_regex, otherwise cross-validation will leak.

## Primary (pre-specified) detector

Correlation-matrix feature (Fisher z, 5 bands) + general-Gaussian LRT with a common covariance matrix (Sec. 2.6.1, linear detector), top-20 features by subject-level t^2 (inside each training fold).

- Window-level AUC 0.671 (95% subject-bootstrap CI 0.563-0.785)
- Subject-level AUC 0.644 (95% CI 0.571-0.713)
- Permutation p-values: window 0.020, subject 0.010 (null window AUC 0.496 +- 0.089)

### Operating points (thresholds from inner folds only)

| level | criterion | P_F | P_D | balanced_acc |
|---|---|---|---|---|
| subject | bayes | 0.286 | 0.455 | 0.584 |
| subject | minpe | 0.357 | 0.576 | 0.609 |
| subject | eer | 0.429 | 0.636 | 0.604 |
| subject | np05 | 0.020 | 0.222 | 0.601 |
| subject | np10 | 0.112 | 0.354 | 0.621 |
| window | bayes | 0.492 | 0.707 | 0.607 |
| window | minpe | 0.353 | 0.518 | 0.583 |
| window | eer | 0.454 | 0.674 | 0.610 |
| window | np05 | 0.017 | 0.230 | 0.607 |
| window | np10 | 0.034 | 0.309 | 0.638 |

## All detectors (exploratory; sorted by subject-level AUC)

Reminder: picking the best of many configurations is optimistically biased; the primary detector above was fixed in advance.

| feature_family | detector | AUC_window | AUC_fold_mean | AUC_subject | AUC_fold_sd |
|---|---|---|---|---|---|
| bp_abs | KDE-naive (nonparametric marginals) | 0.694 | 0.787 | 0.811 | 0.090 |
| bp_abs | Gauss-diagonal (independent) | 0.690 | 0.773 | 0.803 | 0.076 |
| bp_abs | Gauss-quadratic (K0!=K1, Sec 2.6) | 0.714 | 0.781 | 0.786 | 0.058 |
| temporal | KDE-naive (nonparametric marginals) | 0.776 | 0.789 | 0.766 | 0.088 |
| temporal | Gauss-diagonal (independent) | 0.776 | 0.783 | 0.735 | 0.087 |
| bp_abs | Gauss-linear (pooled K, Sec 2.6.1) | 0.632 | 0.680 | 0.704 | 0.152 |
| all_vec | Gauss-quadratic joint (selected from all groups) | 0.676 | 0.703 | 0.702 | 0.159 |
| all_vec | Fusion: sum of per-group Gauss-quadratic LLRs | 0.767 | 0.785 | 0.699 | 0.103 |
| corr_5bands | Gauss-diagonal (independent) | 0.694 | 0.724 | 0.689 | 0.197 |
| corr_5bands | Gauss-quadratic (K0!=K1, Sec 2.6) | 0.650 | 0.679 | 0.685 | 0.174 |
| temporal | Gauss-quadratic (K0!=K1, Sec 2.6) | 0.783 | 0.800 | 0.684 | 0.068 |
| corr_delta | Gauss-diagonal (independent) | 0.705 | 0.725 | 0.682 | 0.194 |
| corr_delta | Gauss-quadratic (K0!=K1, Sec 2.6) | 0.685 | 0.706 | 0.681 | 0.175 |
| bp_rel | Gauss-linear (pooled K, Sec 2.6.1) | 0.649 | 0.714 | 0.681 | 0.073 |
| corr_5bands | KDE-naive (nonparametric marginals) | 0.687 | 0.721 | 0.681 | 0.199 |
| corr_delta | KDE-naive (nonparametric marginals) | 0.695 | 0.719 | 0.671 | 0.196 |
| corr_gamma | Gauss-quadratic (K0!=K1, Sec 2.6) | 0.745 | 0.748 | 0.669 | 0.121 |
| corr_alpha | KDE-naive (nonparametric marginals) | 0.725 | 0.725 | 0.669 | 0.167 |
| corr_alpha | Gauss-diagonal (independent) | 0.737 | 0.730 | 0.668 | 0.164 |
| bp_rel | KDE-naive (nonparametric marginals) | 0.595 | 0.687 | 0.668 | 0.078 |
| corr_gamma | KDE-naive (nonparametric marginals) | 0.738 | 0.764 | 0.667 | 0.054 |
| corr_alpha | Gauss-linear (pooled K, Sec 2.6.1) | 0.715 | 0.691 | 0.666 | 0.159 |
| cov_alpha | Cov-GLRT unknown scale (Sec 2.5+2.6.2) | 0.666 | 0.721 | 0.665 | 0.166 |
| bp_rel | Gauss-diagonal (independent) | 0.635 | 0.697 | 0.665 | 0.075 |
| temporal | Gauss-linear (pooled K, Sec 2.6.1) | 0.567 | 0.597 | 0.663 | 0.122 |

## Performance bounds vs cross-validated error (Sec. 2.7)

| family | k | cov | d2 | s_star | Pe_Chernoff | Pe_Bhattacharyya | Pe_if_equal_cov_Q_d_over_2 | empirical_window_Pe_bayes_CV |
|---|---|---|---|---|---|---|---|---|
| corr_5bands | 20 | full | 1.928 | 0.616 | 0.141 | 0.149 | 0.244 | 0.403 |
| corr_5bands | 20 | pooled | 1.729 | 0.500 | 0.403 | 0.403 | 0.255 | 0.393 |
| bp_rel | 20 | full | 0.948 | 0.603 | 0.205 | 0.212 | 0.313 | 0.424 |
| temporal | 20 | full | 1.262 | 0.687 | 0.014 | 0.021 | 0.287 | 0.269 |

## Effective sample size of the correlation estimates (Sec. 2.4, CRB)

| band | bandwidth_Hz | var_z_within_subject | N_eff | N_nominal | CRB_sd_z | empirical_sd_z |
|---|---|---|---|---|---|---|
| delta | 3 | 0.154 | 9.490 | 60.000 | 0.132 | 0.393 |
| theta | 4 | 0.061 | 19.348 | 80.000 | 0.114 | 0.247 |
| alpha | 5 | 0.036 | 30.716 | 100.000 | 0.102 | 0.190 |
| beta | 17 | 0.027 | 39.681 | 340.000 | 0.054 | 0.165 |
| gamma | 15 | 0.064 | 18.544 | 300.000 | 0.058 | 0.254 |
| broad | 44 | 0.074 | 16.507 | 880.000 | 0.034 | 0.272 |

## Figures
- fig1_connectivity.png, fig2_roc.png, fig3_ranking.png, fig4_llr_distributions.png, fig5_topk_sweep.png, fig5b_shrinkage.png, fig6_permutation.png
