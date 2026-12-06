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

*Execution note (2026-12-05).* `hmm_v3` reached the frozen K = 3 optimum from
seed 47 instead of seed 5; 19 of 50 seeds reach it. The two fits differ by
6×10⁻⁷ in log-likelihood and by at most 2.4×10⁻⁵ in any standardized parameter,
which is within EM's stopping tolerance. Their development Viterbi paths are
identical. `hmm/verify_frozen.py` therefore checks "same optimum" with
documented tolerances, not bit-equality ([check](../results/hmm/hmm_v3/frozen_spec_check.json)).
**The evaluation loads K3_full from the frozen specification.** K1, K2 and K5
come from `hmm_v3`.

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

- **Location:** `results/evaluation/gaussian_hmm/eval_v1/` (folder namespaced per model on 2026-12-05; originally `results/evaluation/eval_v1/`), with a `run.json` recording:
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
2. ~~Write `results/hmm/frozen_spec.json` with `--status frozen`, commit it with
   this protocol, and record the commit.~~ Done 2026-12-05 (commit `5f4f22c`).
3. ~~Run `hmm_v3` (§3) and check K3_full against the frozen parameters.~~ Done
   2026-12-05: same optimum, check passed (see the §3 execution note).
4. Implement and run the development + validation refit described in §4 (D1 = b).
   *Executed 2026-12-05 (`results/hmm/refit_v1/`). **Blocked:** the
   pre-specified rule selects a different K3 regime structure (ARI 0.45 against
   the frozen states). The same structure is 174 log-likelihood units better on
   development alone, so the frozen K3 is a local optimum that k-means++ restarts
   never escape. This was found without any 2025 data. The team must decide on
   an amendment before step 5; see [refit_v1/README.md](../results/hmm/refit_v1/README.md).*
   *Amendment 1 in progress (2026-12-05). A broader EM initialization
   (`hmm_v4`, [`k_checks_v2`](../results/hmm/k_checks_v2/README.md)) shows:
   - every k-means++ optimum was local;
   - K3's best fit is not identified (two structures with ARI 0.37 lie within
     5 log-likelihood units);
   - K3 is the worst model on 2024, while K4 is the best.

   **The team must re-decide K** (K2, K4, or a model with within-regime
   dynamics) before the spec is re-frozen. Until then, the frozen spec, D1 and
   steps 4–5 are on hold. No 2025 data has been used.*
5. *(Order revised in Amendment 1, A1.8: build now; run only after the VAR(1) spec is frozen.)*
   Implement `evaluation/gaussian_hmm/` against this protocol and run it once into
   `results/evaluation/gaussian_hmm/eval_v1/`.

## Approval

| Field | Value |
|---|---|
| Approved by | Project team |
| Date | 2026-12-05 |
| Frozen spec SHA-256 | `262746c344b812741077508306241f8544ea05e96eb397370ab018cca15f3612` |
| Protocol / spec commit | `5f4f22c8665ca458402fab3ac29b16854865a7dd` ("frozen spec and protocol", branch `hmm-modeling`) |
| D1–D6 choices | D1 = (b) refit on dev + val (no refit as sensitivity); D2 include VAR(1); D3 K2 and K5; D4 include; D5 Newey–West + bootstrap; D6 adopt §8 |

## Amendment 1 (DRAFT for team review, 2026-12-05)

**Status: DRAFT, under revision. The K4 proposal (A1.2) failed the A1.7 stability rule. On approval it supersedes the original model and the parts of
§2–§4 and §6 listed below. Everything else stays in force.** It was prepared
before any 2025 result was computed or viewed. The reasons all come from
development and 2024 data.

### Why

1. **The frozen K3 is a local optimum.** The development + validation refit
   (`results/hmm/refit_v1/`) found a K3 structure 174 log-likelihood units
   better on development. None of 450 k-means++ starts reaches it.
2. **Every k-means++ optimum was local.** With broad initialization (random
   contiguous segments and an ATM-quantile start alongside k-means++;
   `hmm_v4`, [`k_checks_v2`](../results/hmm/k_checks_v2/README.md)), higher
   optima appear for every K ≥ 2. No k-means++ start reaches any of them.
3. **At its best fits, K3 is not identified and predicts 2024 poorly.** Two
   structures with ARI 0.37 lie within 4.7 log-likelihood units. It is the worst
   model on 2024: −0.25 per date versus K1, with SE 0.31.
4. **K4 is the most defensible choice.**
   - Its near-best optima agree (ARI 0.95–0.98).
   - 601 further starts (`hmm_v5_k4`) confirm the same optimum.
   - It is best on 2024: +0.60 per date versus K1 (1.7 SE) and +0.59 versus K2 (2.9 SE).
   - It agrees with the automatic validation rule in `hmm_v4`.
   - It splits K2's calm and elevated regimes into two phases each (88–99% nesting).
   - Its states are interpretable and parallel the four regimes of Guidolin &
     Timmermann (2006). K2 was rejected because it adds no 2024 predictive
     power over K1.

### Changes

| ID | Replaces | Change |
|---|---|---|
| A1.1 | Estimation in §2 and the spec | EM uses broad initialization for every model: k-means++ seeds 0–299, random-segment seeds 0–299 (geometric block lengths, mean 40 days) and one ATM-quantile start. The highest development log-likelihood is kept. |
| A1.2 | §2 model | **K4_full** (71 free parameters), states `calm`, `uneasy`, `recovery`, `stress`, ordered by mean log ATM. Specification: [`results/hmm/frozen_spec_v2_draft.json`](../results/hmm/frozen_spec_v2_draft.json), from `hmm_v5_k4`. On approval it is rewritten with `--status frozen` to `results/hmm/frozen_spec_v2.json`, and `frozen_spec.json` becomes historical. |
| A1.3 | §4 and D1 | **Decision needed: revisit D1** (see the preview below). Proposed: **no refit is primary.** The frozen development K4 scores 2025, and the forward recursion still conditions on 2024. Two refits are reported as sensitivity analyses: (i) a *parameter update*, which is EM warm-started from the frozen parameters on development + 2024 and keeps the regime structure; (ii) a *full refit* with the A1.1 initialization, which re-estimates the structure. |
| A1.4 | §3 and D3 sensitivity models | **Proposed: K3 and K5**, the neighbouring state counts, plus the K1 baseline and the VAR(1) reference. They come from a new run with the A1.1 initialization (seeds 0–299), because the `hmm_v4` K5 is not its best optimum. The K2 sensitivity model is dropped. *Team to confirm.* |
| A1.5 | §6 S2 and S3 checks | The pre-specified orderings become calm < uneasy < recovery < stress for ATM level (S2). For forward realized volatility (S3) the expectation is {calm, uneasy} < recovery < stress. |
| A1.6 | §6 S4 | The retrospective profile also reports the transition structure. Pre-registered expectation: exits from `stress` go mostly to `recovery`. |

### A1.7 Stability rule (adopted 2026-12-05, before the stability results were read)

The expanding-window study (`hmm/stability_windows.py`, output
`results/hmm/stability_v1/`) refits K4 with the A1.1 initialization on windows
from 2015-09-01 to 31 December of 2018–2024. It uses no 2025 data. The rule was
fixed by the team before anyone opened its outputs.

- **Counted windows:** ending 2020, 2021, 2022 and 2024. The 2023 window is the
  spec's own sample. The 2018 and 2019 windows are too short to contain every
  regime; they are reported but not counted.
- **A state recurs in a window** if, after Hungarian matching to the spec,
  recall ≥ 0.6 and precision ≥ 0.6 against the spec's Viterbi states on that
  window's dates.
- **K4 is defensible** if each of `calm`, `uneasy`, `recovery` and `stress`
  recurs in at least 3 of the 4 counted windows, **and** the matched `stress`
  state has a negative mean term slope in every counted window.
- **Otherwise** the four-way labels are not treated as stable. The project
  moves to a regime-switching VAR(1) with a shared autoregressive matrix, which
  needs its own development selection before 2025. The coarse calm/elevated
  split and the crisis signature are still reported.

**Outcome (applied 2026-12-05):**
- **K4 fails.** Recurrence in the counted windows: `calm` 3/4, `uneasy` 2/4,
  `recovery` 1/4, `stress` 1/4.
- The `stress` term slope is negative only in the 2022 window.
- Details are in [stability_v1](../results/hmm/stability_v1/README.md).
- **Per the rule, A1.2 (adopt K4) is withdrawn.** Amendment 1 must be revised
  around a regime-switching VAR(1) with a shared autoregressive matrix,
  selected on development data before 2025.

### Refit preview (development + 2024, no 2025 data)

Run: `refit_model.py --spec results/hmm/frozen_spec_v2_draft.json --sensitivity-run results/hmm/hmm_v4 --comparison-models K1_full --seeds 300 --allow-draft --output-dir results/hmm/refit_v2_preview`.

| Fit on 2015-09 to 2024-12 | Log-lik | ARI vs frozen K4 | ATM order kept |
|---|---:|---:|---|
| Frozen development parameters (no refit) | −6,053.3 | 1 | yes |
| Parameter update (warm start only) | −5,897.3 | **0.97** | yes |
| Full refit, best of 602 starts (segments seed 162) | **−5,832.6** | **0.31** | **no** |

- **The full refit reorganizes the regimes again**, as it did for K3. After
  Hungarian matching, "recovery" (ATM 21.6%) sits above "stress" (19.9%), so
  the names no longer fit.
- **The full-refit optimum is not identified.** Among the six best fits
  (within 3.1 units), two have ARI 0.54 and 0.59 with the best.
- **Unlike K3, the development K4 optimum stands.** EM on development from the
  full-refit structure reaches only −5,242.5, which is 17.7 units below the
  frozen −5,224.8.
- **The parameter update keeps the frozen structure.** State means move by at
  most about one volatility point, and durations stay at 29–46 days. But it is
  65 log-likelihood units below the development + 2024 maximum, so it is a
  deliberate local update, not an MLE.

Conclusion: under the approved D1 (full refit primary), 2025 would be scored by
a different and poorly identified regime model from the one characterized and
named here. Hence the proposal in A1.3.

### A1.8 Team decisions after the stability outcome (2026-12-05)

These replace the withdrawn A1.2–A1.4 proposals. No 2025 data had been used.

1. **The Gaussian HMM evaluation covers two models:**
   - **K3_full as pre-registered.** This is the approved protocol (§1–§9)
     unchanged, including D1: the development + validation refit in
     `results/hmm/refit_v1/` is primary and no refit is sensitivity. Comparison
     models K1, K2 and K5 come from `hmm_v3`. The VAR(1) reference stays.
   - **K4_full, labelled exploratory** (§1 rule 3). It uses the draft spec
     v2 (`results/hmm/frozen_spec_v2_draft.json`, development parameters) and,
     as a further exploratory view, the refit preview in
     `results/hmm/refit_v2_preview/`. Its known instability
     ([stability_v1](../results/hmm/stability_v1/README.md)) is reported alongside.
2. **Next model: regime-switching VAR(1) with a shared autoregressive matrix**,
   developed on its own branch with its own protocol
   (`docs/evaluation_protocol_msvar.md`) and folders (`msvar/`,
   `results/msvar/`, `evaluation/msvar/`).
3. **Execution order:**
   1. Build the Gaussian HMM evaluation code now.
   2. The spline evaluation may run now; its 2025 errors are already
      published in `results/splines/full_study_v1/`.
   3. **The Gaussian HMM's 2025 run is held** until the VAR(1) specification
      is frozen and committed.
   4. Then both models' evaluations run, once each. This keeps 2025 unseen
      during VAR(1) design.

### Approval of Amendment 1

| Field | Value |
|---|---|
| Approved by | |
| Date | |
| Spec v2 SHA-256 | |
| Commit | |
| A1.3 D1 choice | |
| A1.4 sensitivity models | |
