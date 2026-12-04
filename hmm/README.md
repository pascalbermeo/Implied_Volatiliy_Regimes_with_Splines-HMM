# HMM regime modeling

**Status: first implementation (`hmm_v1`) complete; settings open for team review.**
Input is the frozen spline handoff `results/splines/daily_features.parquet`
(2,514 dates, four features). Nothing here refits spline surfaces.

| File | Responsibility |
|---|---|
| `gaussian_hmm.py` | Gaussian-emission HMM in NumPy/SciPy: scaled forward–backward, Baum–Welch (EM), Viterbi, filtered/smoothed probabilities, missing-date handling. |
| `fit_hmm.py` | Load features, learn transformations on development only, fit candidates, score them on 2024, save/load parameters. |
| `infer_regimes.py` | Dated filtered/smoothed/Viterbi outputs, per-date predictive log-likelihood, regime profiles. |
| `run_hmm.py` | Coordinate the stage and write `results/hmm/<run>/`. |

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

## Open decisions for the team

- Candidate range (extend to K = 6–8?) and whether to prefer a smaller K for interpretability.
- Log ATM transform (`--no-log-atm` runs the alternative).
- Whether to refit on development + validation before the 2025 evaluation (currently no refit).
