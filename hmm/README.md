# HMM regime modeling

**Status: model frozen as K3_full in [results/hmm/frozen_spec.json](../results/hmm/frozen_spec.json),
team-approved 2026-12-05. The [2025 evaluation protocol](../docs/evaluation_protocol.md) is approved:
2025 is scored with a development + validation refit, and the no-refit model is the sensitivity analysis.**
Input is the frozen spline handoff `results/splines/daily_features.parquet`
(2,514 dates, four features). Nothing here refits spline surfaces.

| File | Responsibility |
|---|---|
| `gaussian_hmm.py` | Gaussian-emission HMM in NumPy/SciPy: scaled forward–backward, Baum–Welch (EM), Viterbi, filtered/smoothed probabilities, missing-date handling. |
| `fit_hmm.py` | Load features, learn transformations on development only, fit candidates, score them on 2024, save/load parameters. |
| `infer_regimes.py` | Dated filtered/smoothed/Viterbi outputs, per-date predictive log-likelihood, regime profiles. |
| `run_hmm.py` | Coordinate the stage and write `results/hmm/<run>/`. |
| `check_state_counts.py` | Development-only checks for the number of states: BIC/ICL, forecast pseudo-residuals, seed stability, state profiles and nesting. |
| `freeze_model.py` | Copy the chosen candidate's parameters, provenance, state names and selection evidence into a specification JSON (draft or frozen). Never overwrites. |
| `refit_model.py` | Refit the frozen model and comparison models on development + validation (warm start + restarts, Hungarian state matching); writes both parameter sets and dated outputs. |
| `state_matching.py` | Shared helpers: Hungarian state alignment and adjusted Rand index. |
| `verify_frozen.py` | Check that a run reaches the frozen candidate's optimum (inputs, transform, parameters, log-likelihood, development Viterbi path); writes `<run>/frozen_spec_check.json`. |

```bash
.venv/bin/python hmm/run_hmm.py --output-dir results/hmm/hmm_v1
.venv/bin/python -m unittest tests.test_hmm
```

Options: `--states 1 2 3 4 5`, `--covariance full diag`, `--seeds 10`,
`--no-log-atm`, `--max-iter`, `--tol`. Output folders are never overwritten.

## Model

Observation y_t = (log atm_level, downside_skew, curvature, term_structure),
standardized with development-period mean and standard deviation.
Hidden state s_t ∈ {0..K-1} follows a first-order Markov chain with transition
matrix A; y_t | s_t = k ~ N(μ_k, Σ_k), Σ_k full or diagonal.

- **Estimation:** Baum–Welch on development dates (2015-09 to 2023-12) only,
  10 k-means++ restarts per candidate, keeping the highest training
  log-likelihood. Converged when the log-likelihood changes by < 1e-6.
  A covariance floor of 1e-6 keeps Σ_k positive definite.
- **Missing date (2017-08-17):** kept in the sequence with emission likelihood
  1, so the chain makes its normal transitions through that day but receives no
  evidence. It is neither imputed nor dropped, and its neighbors are not treated
  as adjacent. Each step is one trading date in the handoff.
- **Selection:** maximum 2024 one-step predictive log-likelihood
  Σ_t log p(y_t | y_1..y_{t-1}), running the forward recursion from 2015 with
  parameters fixed. AIC/BIC on the training likelihood are also reported.
  2025 is not used for any choice.
- **State labels:** within each model, states are ordered by mean ATM level
  (state 0 = calmest). Labels are not comparable across different K.

## Outputs (`results/hmm/hmm_v1/`)

| File | Contents |
|---|---|
| `run.json` | Input hash and spline run IDs, feature order, transformation parameters, missing-date policy, settings, seeds, versions. |
| `candidates.csv` | Per candidate: K, covariance type, parameter count, convergence, train log-likelihood, AIC, BIC, validation log-likelihood, persistence. |
| `models.npz` | Parameters of every candidate (`<id>__start/transition/means/covariances`); load with `fit_hmm.load_models`. |
| `selected_model.json` | Selected model with transitions, expected durations, means in feature units. |
| `regimes.parquet` | Every candidate × date: `filtered_p*` (real time), `smoothed_p*` (retrospective), `viterbi_state` (retrospective). |
| `predictive_loglik.parquet` | Per-date predictive log-likelihood for every candidate; sum by `split` for held-out comparisons, including 2025. |
| `selected_regime_profile.csv` | Selected model's states (Viterbi): mean features, 21-day realized vol, return std, share of dates. |
| `selected_episode_lengths.csv` | Distribution of consecutive run lengths per state. |

## hmm_v1 results

Validation log-likelihood per date: K1 −3.89, K2 −3.66, K3 −3.65, K4 −3.68,
**K5 −3.31** (full covariance; diagonal is worse at every K). BIC also falls
monotonically up to K=5. **K5_full was selected, which is the edge of the
grid**, so larger K should be checked before treating 5 as final; K2/K3 are
the more interpretable alternatives with similar validation scores to each other.

| State | ATM IV | Skew | Curvature | Term slope | Realized vol 21d | Share | Expected duration (days) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8.8% | 1.01 | 17.4 | 0.11 | 7.3% | 14% | 48 |
| 1 | 12.2% | 0.85 | 9.1 | 0.08 | 11.5% | 37% | 46 |
| 2 | 15.8% | 1.07 | 9.0 | 0.10 | 14.6% | 20% | 25 |
| 3 | 20.5% | 0.77 | 1.0 | −0.01 | 21.4% | 23% | 27 |
| 4 | 31.4% | 1.09 | 0.9 | −0.10 | 37.3% | 6% | 22 |

The calmest regimes have upward-sloping term structure and strong smile
curvature; the stressed regime has an inverted term structure. These are
retrospective (Viterbi) associations, not real-time signals or causal claims.

## hmm_v2: candidate range extended to K = 8

`run_hmm.py --states 1 2 3 4 5 6 7 8 --output-dir results/hmm/hmm_v2`; all
other settings unchanged, so K ≤ 5 rows reproduce hmm_v1 exactly.

| K | Val ll/date (full) | Val ll/date (diag) | BIC (full) | BIC (diag) |
|---:|---:|---:|---:|---:|
| 1 | −3.888 | −4.718 | 19,539 | 23,854 |
| 2 | −3.658 | −4.384 | 14,698 | 17,757 |
| 3 | −3.651 | −4.380 | 12,769 | 15,403 |
| 4 | −3.681 | −3.886 | 11,026 | 13,959 |
| 5 | −3.307 | −3.678 | 10,140 | 12,742 |
| 6 | −3.476 | **−3.175** | 9,763 | 11,536 |
| 7 | −3.301 | −3.233 | 8,983 | 10,901 |
| 8 | −3.530 | **−3.067** | 8,077 | 10,335 |

The rule selected **K8_diag, again at the grid edge.** Findings:

- **BIC never turns up** through K = 8 for either covariance type, so BIC
  does not identify a state count on 2,096 daily observations. Daily features are
  strongly autocorrelated, so the "n" in BIC overstates the independent information.
- **Validation likelihood is not monotone** for full covariance (peaks at K5/K7)
  and keeps improving for diagonal. With only 252 validation dates, differences
  of ~0.1–0.2 per date are within the noise from EM local optima (seed spreads
  of 50–600 log-likelihood units in `candidates.csv`).
- Large-K models split the same volatility ladder more finely
  (ATM 8.5% → 40%) and shorten expected durations to 11–31 days; K8_diag's top
  state (2.6% of dates, ATM 40%, curvature −3.2, term slope −0.33) is essentially
  the March 2020 crash.

So the likelihood criteria alone do not pin down K. Recommendation for team discussion: report
K = 2–3 as the parsimonious, interpretable regime model and K ≥ 5 as evidence
that the surface's level is better described as a continuum than a few discrete
states, rather than continuing to enlarge the grid.

## hmm_v3: sensitivity models with 50 restarts

`run_hmm.py --states 1 2 3 4 5 --covariance full --seeds 50 --output-dir results/hmm/hmm_v3`
(evaluation protocol §3). This run supplies the K1 baseline and the K2 and K5
sensitivity models.

| K | Train log-lik (v3) | Train log-lik (v2) | Best seed (v3) | 2024 val ll/date (v3) | 2024 val ll/date (v2) |
|---:|---:|---:|---:|---:|---:|
| 1 | −9,716.19 | −9,716.19 | 0 | −3.888 | −3.888 |
| 2 | −7,230.42 | −7,230.42 | 4 | −3.657 | −3.657 |
| 3 | −6,193.52 | −6,193.52 | 47 | −3.651 | −3.651 |
| 4 | −5,241.67 | −5,241.67 | 9 | −3.681 | −3.681 |
| 5 | **−4,645.31** | −4,710.48 | 42 | −3.433 | −3.307 |

- **K3_full reaches the frozen optimum**: the [check](../results/hmm/hmm_v3/frozen_spec_check.json)
  passed, with the same log-likelihood within 6×10⁻⁷ and an identical
  development Viterbi path. The best seed differs (47 vs 5) because 19 of 50
  seeds reach this optimum. The evaluation still loads K3_full from the frozen spec.
- **K5_full is now the best of 50 restarts**, 65 units above the `hmm_v2` local
  optimum. It matches `k_checks_v1`. The better-fitting K5 scores *worse* on
  2024 (−3.433 vs −3.307 per date). This confirms that the earlier 2024 ranking
  of K ≥ 5 depended on which EM optimum was found.
- `selected_model.json`, `selected_regime_profile.csv` and
  `selected_episode_lengths.csv` are the runner's automatic outputs for K5_full.
  They are **not used**; the frozen spec governs. The profile pools all dates,
  including 2025, so do not open it before the evaluation run.

## Number-of-states checks (development only)

[`results/hmm/k_checks_v1/`](../results/hmm/k_checks_v1/README.md) applies the
pragmatic procedure of Pohle et al. (2017) to full-covariance K = 1–5, using
development dates only. BIC and ICL keep falling through K = 5. Pseudo-residual
marginals are close to normal from K = 3, apart from the term-slope lower tail
that only K = 5's crisis state absorbs. Lag-1 autocorrelation stays at
0.80–0.93 for every K, so extra states mostly absorb within-regime persistence.
EM stability drops with K: 100% of 50 restarts reach the best optimum at K = 2,
38% at K = 3, 18% at K = 4 and 4% at K = 5. The saved K5_full is not the best of
50 restarts. K = 3 gives well-separated, persistent states: calm; elevated with a
flat smile; stressed with steep skew.

## Team decisions (2026-12-05)

- **State count: K3_full**, frozen in `results/hmm/frozen_spec.json` (states:
  calm / elevated_flat_smile / stressed_steep_skew). It was chosen by the
  pragmatic procedure using `k_checks_v1`, not by the automatic validation rule.
  `frozen_spec_draft.json` is the historical draft, with identical parameters.
- Log ATM transform and development standardization: kept.
- Parameters for 2025 (D1): refit on development + validation with K, covariance
  and scaler fixed, using a warm start plus 50 restarts and state matching. The
  no-refit model is the sensitivity analysis.
- Comparison models, metrics, uncertainty and the inference method for each
  analysis (D2–D6): see [docs/evaluation_protocol.md](../docs/evaluation_protocol.md).
- Done: the `hmm_v3` sensitivity run (below) and the development + validation
  refit (`refit_model.py`, [refit_v1](../results/hmm/refit_v1/README.md)).
  **Open issue:** the refit revealed that the frozen K3 is a local optimum. With
  broader initialization (`run_hmm.py --init-strategies kmeans++ segments atm_quantile`,
  run `hmm_v4`, checks in [k_checks_v2](../results/hmm/k_checks_v2/README.md)),
  every K ≥ 2 has higher optima that k-means++ never reaches. K3's best
  structure is not identified, and K3 is the worst model on 2024 while K4 is
  the best. **Team chose K4** (2026-12-05): draft spec v2 in `results/hmm/frozen_spec_v2_draft.json` (calm / uneasy / recovery / stress). The refit preview ([refit_v2_preview](../results/hmm/refit_v2_preview/README.md)) shows that a full development + 2024 refit changes the regimes, so Amendment 1 proposes revisiting D1. **The expanding-window stability study ([stability_v1](../results/hmm/stability_v1/README.md)) then failed K4 under the pre-agreed rule.** Only `calm` recurs; `recovery` and `stress` recur in 1 of 4 windows. Next: a regime-switching VAR(1) with a shared autoregressive matrix (`stability_windows.py` added).

## References

- Pohle, J., Langrock, R., van Beest, F. M., & Schmidt, N. M. (2017).
  Selecting the number of states in hidden Markov models: Pragmatic solutions
  illustrated using animal movement. *Journal of Agricultural, Biological and
  Environmental Statistics*, 22(3), 270–293.
  [doi:10.1007/s13253-017-0283-8](https://doi.org/10.1007/s13253-017-0283-8).
  Preprint: "Selecting the number of states in hidden Markov models — pitfalls,
  practical challenges and pragmatic solutions",
  [arXiv:1701.08673](https://arxiv.org/abs/1701.08673).
  Basis for `check_state_counts.py`. It shows that information criteria tend to
  select too many states when the model is misspecified, and it proposes a
  six-step procedure:
  1. Fix the candidate range in advance.
  2. Inspect the fitted states.
  3. Check the models with pseudo-residuals.
  4. Use the information criteria only as guidance.
  5. Choose pragmatically.
  6. Report several models when none clearly wins.

  The project's reading used the arXiv version (HTML, v2). Check quotations and
  section numbers against the journal version before citing them.
