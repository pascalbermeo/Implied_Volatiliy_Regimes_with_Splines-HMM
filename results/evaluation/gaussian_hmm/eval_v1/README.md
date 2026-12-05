# Gaussian HMM evaluation: eval_v1

Produced by `evaluation/gaussian_hmm/run_evaluation.py` on 2026-12-05 following [the protocol](../../../../docs/evaluation_protocol.md) §5-§8 and Amendment 1 (A1.8).

- **Target split:** evaluation (2025-01-02 to 2025-08-29); window 2015-09-01 to 2025-08-29. Nothing dated later was read.
- **K3_full: pre-registered.** `refit_dev_val` is primary (D1 = b), `no_refit` is the sensitivity analysis.
- **K4_full: exploratory** (draft spec v2 development parameters as `no_refit`; refit preview as `refit_dev_val`). It failed the A1.7 stability rule; see `k4_stability*.csv`.
- Filtered results are real-time; smoothed and Viterbi results are retrospective.

| File | Contents |
|---|---|
| `atm_order_check_target.csv` | S2 pre-specified ATM ordering check (A1.5 order for K4) |
| `dated_regimes.parquet` | Focal models' dated predictive log-likelihood and filtered/smoothed/Viterbi states |
| `episodes_retrospective.csv` | S4 Viterbi episode list (retrospective) |
| `fit_criteria.csv` | S1 descriptive log-likelihood, AIC, BIC on each parameter set's fit sample |
| `forward_rv_by_state.csv` | S3 forward 21-day RV by filtered state, full window and target split, HAC SEs |
| `forward_rv_ordering.csv` | S3 pre-specified ordering check and highest-minus-lowest contrast |
| `forward_rv_panel.csv` | Dates with ATM level, forward and trailing realized volatility |
| `forward_rv_regression.csv` | S3 D4 regression coefficients with HAC SEs |
| `forward_rv_regression_tests.csv` | S3 D4 joint Wald test of the filtered state probabilities |
| `k4_stability.csv` | K4 instability (stability_v1): recurrence per state and window under A1.7 |
| `k4_stability_summary.csv` | K4 instability: counted windows recurring per state |
| `paired_differences.csv` | §5 paired daily differences (focal minus comparator), Newey-West lag 21, block bootstrap, reading |
| `predictive_loglik_by_split.csv` | §5 total and per-date predictive log-likelihood per model, parameter set and split |
| `predictive_loglik_daily.csv` | §5 daily one-step predictive log-likelihood, every model and window date |
| `predictive_loglik_monthly.csv` | §5 per-month predictive log-likelihood in the target split |
| `regime_durations_target.csv` | S2 filtered episode lengths vs expected durations |
| `regime_feature_means_target.csv` | S2 target-split feature means by filtered state vs model and spec profiles |
| `regime_shares_target.csv` | S2 share of target-split dates by state (filtered real-time; smoothed/Viterbi retrospective) |
| `regime_switches_target.csv` | S2 switches and episodes in the target split |
| `retrospective_profile.csv` | S4 state profiles (Viterbi, smoothed; filtered alongside) over the window |
| `spline_error_summary.csv` | S5 spline error summary, copied from the spline evaluation run |
| `transition_checks.csv` | S4 A1.6 check for K4: exits from stress go mostly to recovery |
| `transition_matrix.csv` | S4 transition probabilities, exit shares and Viterbi transition counts |
| `var1_parameters.csv` | D2 VAR(1) reference estimates per parameter set |
| `figures/` | Figures (PNG and PDF): timelines, target-split probabilities, forward RV, example surfaces, K selection |
| `README.md` |  |
