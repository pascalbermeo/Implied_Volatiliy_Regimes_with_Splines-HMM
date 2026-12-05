# Evaluation protocol for the 2025 holdout

**Status: APPROVED by the project team on 2026-12-05. Binding for the 2025 evaluation.**

This protocol fixes the model, metrics, comparisons and interpretation analyses
**before any 2025 HMM result is computed or viewed**. The team has resolved
decisions D1–D6 (§9), and the model is frozen in
[`results/hmm/frozen_spec.json`](../results/hmm/frozen_spec.json). The protocol
and that specification are committed together, and the evaluation then runs
once against them. The spline stage followed the same freeze-then-assess
discipline ([frozen spline spec](../results/splines/frozen_spec.json)).

## 1. Integrity rules

1. **Nobody opens 2025 rows of HMM outputs except through the single evaluation
   run defined here.** That includes
   `predictive_loglik.parquet` and `regimes.parquet` in `results/hmm/hmm_v1/`
   and `hmm_v2/`, which already contain 2025 values for every candidate. Nobody
   computes any 2025 HMM statistic either. The 2025 spline reconstruction errors
   are already reported in `results/splines/full_study_v1/`. They were produced
   after the spline settings were frozen and are not affected by this rule.
2. **After a 2025 number is seen, none of these change:**
   - the state count
   - covariance type
   - feature transform
   - input features
   - the parameter policy for 2025 (D1)
   - the comparison set
3. Any analysis not listed here is **exploratory** and must be labelled that way
   in the report.
4. Results that use future observations (smoothed probabilities, Viterbi paths)
   are always labelled **retrospective**. They are never described as real-time
   signals. All associations are described as associations, not causal effects.

## 2. Model under evaluation

| Item | Value |
|---|---|
| Specification | [`results/hmm/frozen_spec.json`](../results/hmm/frozen_spec.json) (status `frozen`), written by `hmm/freeze_model.py` |
| Candidate | `K3_full`: Gaussian HMM, 3 states, full covariance, 50 free parameters |
| Features | log ATM level, downside skew, curvature, term slope; standardized with development mean/sd |
| States | 0 `calm`, 1 `elevated_flat_smile`, 2 `stressed_steep_skew` (ordered by mean log ATM) |
| Training | Development 2015-09 to 2023-12 (2,096 observed dates); best of 10 restarts, also best of 50 in `results/hmm/k_checks_v1/` |
| Selection basis | Pragmatic order selection (Pohle et al. 2017); evidence in [`results/hmm/k_checks_v1/README.md`](../results/hmm/k_checks_v1/README.md) |
| Missing date | 2017-08-17 kept in the sequence with emission likelihood 1. The 2025 sample has no missing dates (165 of 165 complete). |

The frozen specification was written on 2026-12-05 with:

```bash
python hmm/freeze_model.py --status frozen --parameters-for-2025 refit_dev_val \
    --approved-by "Project team" --output results/hmm/frozen_spec.json
```

Its parameters and transform are identical to those in
`results/hmm/frozen_spec_draft.json`, which is kept as the historical draft. The
frozen file also records decision D1 and the refit procedure.

## 3. Comparison models

| Model | Role | Source |
|---|---|---|
| `K3_full` | Primary | Frozen specification |
| `K1_full` | Required baseline: one Gaussian, no regimes | `hmm_v3` (below) |
| `K2_full`, `K5_full` | Sensitivity (D3) | `hmm_v3` |
| Gaussian VAR(1) | Reference for serial dependence (D2) | Fitted in the evaluation stage |

**`hmm_v3`.** The K5 saved in `hmm_v1/v2` is a local optimum, so sensitivity
models are refitted with more restarts and all other settings unchanged:

```bash
python hmm/run_hmm.py --states 1 2 3 4 5 --covariance full --seeds 50 --output-dir results/hmm/hmm_v3
```

`hmm_v3`'s automatic `selected_model.json` is ignored; the frozen spec governs.
Before use, check that `hmm_v3`'s K3_full parameters equal the frozen ones. They
should, because seeds 0–49 include the seed that found the best optimum.

**VAR(1) reference (if D2 = include).**
- Model: `y_t = c + A y_{t-1} + e_t`, with `e_t ~ N(0, Σ)` on the same
  standardized features. Fitted by least squares/MLE on development pairs,
  excluding pairs that touch 2017-08-17. 30 parameters.
- Day after a missing date: use the two-step predictive distribution.
- This model answers a different question from the HMM: how much of the
  predictive likelihood comes from day-to-day persistence. It is reported as a
  reference, not as a competing regime model.

## 4. Parameters used for 2025 (D1)

**Decision: option (b) is primary. Option (a) is the pre-specified sensitivity analysis.**

- **Option (a): no refit.** Use the development-fitted parameters as frozen. The
  forward recursion runs from 2015-09-01, so the 2025 state beliefs already
  reflect 2024 observations.
- **Option (b): refit on development + validation** (2015-09 to 2024-12, 2,348
  observed dates), with K, covariance and transform fixed. The standardization stays at
  development values. EM uses a warm start from the frozen parameters plus 50
  k-means++ restarts, keeping the highest likelihood. States are matched to the
  frozen states by Hungarian matching on means, and the report gives the
  adjusted Rand index between the frozen and refit Viterbi paths over
  development + validation. Baselines and sensitivity models are refit the same
  way.

Whichever option is primary, the other is reported as a pre-specified
sensitivity analysis.

## 5. Primary metric: 2025 predictive log-likelihood

- **Definition:** `ℓ_t = log p(y_t | y_1, …, y_{t-1}; θ)`, from the forward
  recursion started on 2015-09-01, with θ fixed under the D1 policy.
- **Sample:** the 165 evaluation dates, 2025-01-02 to 2025-08-29.
- **Report per model:** the total, the per-date mean, and the per-month mean.
  Development and 2024 values go alongside for context.
- **Comparisons:** paired daily differences `d_t = ℓ_t(K3) − ℓ_t(other)` for K1
  (primary comparison), K2, K5 and VAR(1).
- **Uncertainty (D5):** the mean of `d_t` with a Newey–West (Bartlett, lag 21)
  standard error. As a robustness check, add a moving-block bootstrap (21-day
  blocks, 4,000 replications, seed 6416). Plain iid SEs are not reported as
  inference, since daily scores are strongly autocorrelated.
- **Reading, fixed in advance:**
  - |mean d| < 1 SE: no detectable difference.
  - 1–2 SE: weak evidence.
  - more than 2 SE: clear difference.

  No model is re-chosen based on this result.

## 6. Secondary analyses

**S1. Descriptive fit criteria.** Development log-likelihood, AIC and BIC with
n = 2,096 observed development dates and the parameter count from
`n_free_parameters`. Under D1(b), the dev+val versions are reported as well.
These are descriptive only; they did not select K.

**S2. Out-of-sample regime behaviour (2025, filtered).**
- Share of 2025 dates by filtered argmax state.
- Number of switches and filtered episode lengths, compared with the expected
  durations in the specification.
- 2025 feature means by filtered state, compared with the development profile
  in the specification.
- Pre-specified check: the ATM ordering calm < elevated < stressed holds in 2025.
- 2025 smoothed and Viterbi states are shown separately and labelled retrospective.

**S3. Forward realized volatility by state (prospective association).**
- **Forward realized volatility:** `RV_fwd(t) = sqrt(252) × sd(log_return_{t+1..t+21})`
  (ddof = 1), from `data/processed/underlying_daily.parquet`.
- **Valid dates:** only those with a complete 21-day forward window. Underlying
  data end on 2025-08-29, so about 144 of the 2025 dates qualify.
- **Grouping:** the filtered argmax state at t, which uses information up to t
  only.
- **Report:** mean and median RV_fwd per state, for the full sample and for 2025
  separately, with Newey–West (lag 21) SEs because windows overlap.
- **Pre-specified check:** monotone ordering calm < elevated < stressed.
- **D4 (optional regression):** RV_fwd(t) on log ATM IV(t), trailing 21-day RV(t)
  and filtered state probabilities, with HAC SEs. It asks whether the regime
  carries information beyond the current IV level.

**S4. Retrospective interpretation (2015-09 to 2025-08; smoothed/Viterbi; labelled retrospective).**
- State profile table: features, trailing realized vol, daily return mean/sd,
  and worst daily return.
- Transition matrix and expected durations.
- Episode list.
- Timeline figure: ATM IV coloured by state, with filtered probabilities underneath.

**S5. Spline surface evaluation.**
- **Data:** saved scoring predictions (`model_role = score`) in
  `results/splines/full_study_v1/`. Nothing is refitted.
- **Metrics, in volatility points:** pooled RMSE, pooled MAE, mean daily RMSE,
  7–30-day RMSE, and the constant daily-IV baseline.
- **Breakdown:** by split and by maturity and moneyness bucket.
- 2025 is the final assessment. Recomputed values must equal `split_metrics.csv`.
- These are surface-reconstruction errors and are never mixed with HMM
  likelihoods.

## 7. Inference method by analysis

| Analysis | Method | Label |
|---|---|---|
| Predictive log-likelihood (§5) | Forward recursion, one step ahead | Prospective |
| S2 regime behaviour in 2025 | Filtered probabilities | Real-time |
| S3 forward realized volatility | Filtered state at t | Prospective |
| S4 profiles, timeline, episodes | Smoothed / Viterbi (filtered shown alongside) | Retrospective |

## 8. Outputs

- **Location:** `results/evaluation/eval_v1/`, with a `run.json` recording:
  - protocol commit hash
  - frozen-spec hash
  - input run IDs and hashes
  - D1 option used
  - package versions
- **Tables:**
  - predictive log-likelihood with paired differences and SEs
  - fit criteria
  - 2025 regime summary
  - forward realized volatility by state
  - retrospective state profile
  - transition matrix
  - spline error summary
- **Figures (D6):**
  - regime timeline (2015–2025)
  - 2025 filtered probabilities
  - forward realized volatility by state
  - example calm and stressed surfaces
  - the K-selection figures from `k_checks_v1`

Every output names its model, inference method and evaluated period.

## 9. Decisions (resolved 2026-12-05)

| ID | Decision | Options | Team decision |
|---|---|---|---|
| D1 | Parameters used for 2025 | (a) no refit; (b) refit on dev + val | **(b) refit on dev + val is primary**, with the warm start, 50 restarts and state matching in §4. (a) is the sensitivity analysis. |
| D2 | VAR(1) reference | include / omit | **Include**, presented as a persistence reference |
| D3 | Sensitivity models | K2 and/or K5 | **Both**, from `hmm_v3` |
| D4 | Forward-RV regression in S3 | include / omit | **Include** as secondary |
| D5 | Uncertainty method | Newey–West lag 21 / block bootstrap / both | **Newey–West primary**, bootstrap robustness |
| D6 | Report figures and tables | list in §8 | **Adopt §8** |

## 10. Execution order

1. ~~Resolve D1–D6 and mark this protocol APPROVED.~~ Done 2026-12-05.
2. ~~Write `results/hmm/frozen_spec.json` with `--status frozen`.~~ Done
   2026-12-05. **Next:** commit it together with this protocol and record the
   commit hash below.
3. Run `hmm_v3` (§3) and check K3_full against the frozen parameters.
4. Implement and run the development + validation refit described in §4 (D1 = b).
5. Implement `evaluation/` against this protocol and run it once into
   `results/evaluation/eval_v1/`.

## Approval

| Field | Value |
|---|---|
| Approved by | Project team |
| Date | 2026-12-05 |
| Frozen spec SHA-256 | `262746c344b812741077508306241f8544ea05e96eb397370ab018cca15f3612` |
| Protocol / spec commit | *(record after committing)* |
| D1–D6 choices | D1 = (b) refit on dev + val (no refit as sensitivity); D2 include VAR(1); D3 K2 and K5; D4 include; D5 Newey–West + bootstrap; D6 adopt §8 |
