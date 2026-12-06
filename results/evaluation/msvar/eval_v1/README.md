# MS-VAR evaluation: evaluation

- Target split: **evaluation** (2025-01-02 to 2025-08-29)
- Frozen spec: `results/msvar/frozen_spec.json` (SHA-256 `fd19ee8e8e056968d9e836f21f017a6fb66803fa02f25a8d2199d0e512014457`)
- Commit: `0665e2434099a958a6052a77efa1fd2054a8b43e` (dirty: False)

## Primary comparison (no_refit): MS-VAR K3 minus VAR(1)

Mean daily difference 1.676, Newey-West SE 0.552, ratio 3.04, bootstrap SE 0.604: **clear difference**.

## Files

- `predictive_loglik_by_split.csv`: §6 total and per-date one-step predictive log-likelihood per model, parameter set, split
- `predictive_loglik_monthly.csv`: §6 per-month predictive log-likelihood in the target split
- `paired_differences.csv`: §6 K3 - VAR(1) per parameter set (primary: no_refit), refit effects; Newey-West lag 21, block bootstrap, reading
- `regime_shares_target.csv`: Filtered (real-time) regime shares in the target split vs development
- `regime_durations_target.csv`: Filtered episodes and switches vs expected durations
- `regime_feature_means_target.csv`: Feature means and mean |daily change of log ATM| by filtered state vs development profiles
- `forward_rv_by_state.csv`: Forward 21-day realized volatility by filtered state (prospective), HAC SEs
- `retrospective_profile.csv`: Viterbi profiles over the window (retrospective)
- `transition_matrix.csv`: Primary K3 transition probabilities
- `episodes_retrospective.csv`: Viterbi episodes over the window (retrospective)
- `dated_regimes.parquet`: Per date, model and parameter set: predictive log-likelihood, filtered/smoothed/Viterbi states
- `figures/`: Timeline, target-split probabilities, forward RV by state, cumulative K3 - VAR(1) log-likelihood
