# Development + validation refit (decision D1) and a local-optimum finding

Produced by `hmm/refit_model.py`, following §4 of the
[evaluation protocol](../../../docs/evaluation_protocol.md) and the refit
procedure recorded in [`frozen_spec.json`](../frozen_spec.json):

- Data: 2015-09 to 2024-12, 2,348 observed dates.
- Fixed: K, covariance type, transform, and the development scaler.
- Fitting: warm start from the development-fitted parameters plus 50 k-means++
  restarts. The highest log-likelihood is kept.
- Labels: Hungarian matching to the development-fitted states.

**No 2025 row was read or summarized.** `regimes.parquet` and
`predictive_loglik.parquet` contain 2025 rows for both parameter sets. Open them
only in the evaluation run.

## Files

| File | Contents |
|---|---|
| `candidates.csv` | Per model: selected initialization, refit log-likelihood, how many fits reach it, AIC/BIC (n = 2,348), ARI and Viterbi agreement versus the development-fitted parameters, largest mean shift |
| `restarts.csv` | All 51 fits per model (K1: warm start only) |
| `state_comparison.csv` | State means in feature units, expected durations and occupancy on fit dates, for both parameter sets |
| `models_refit_dev_val.npz`, `models_no_refit.npz` | The two parameter sets (K1, K2, K3, K5) |
| `regimes.parquet`, `predictive_loglik.parquet` | Dated outputs for every date, with a `parameter_set` column (`refit_dev_val`, `no_refit`) |
| `run.json` | Provenance, procedure, versions |

## Results

| Model | Selected start | Refit log-lik | Fits reaching it | ARI vs no-refit | Max mean shift (sd units) |
|---|---|---:|---:|---:|---:|
| K1_full | warm start | −10,662.4 | 1/1 | 1.000 | 0.07 |
| K2_full | warm start | −8,054.1 | 1/51 | 0.934 | 0.14 |
| **K3_full** | **seed 17** | **−6,761.2** | **2/51** | **0.448** | **0.95** |
| K5_full | warm start | −5,293.1 | 1/51 | 0.864 | 0.17 |

For K1, K2 and K5 the refit updates the parameters and keeps the regime
structure. **For K3, the pre-specified rule selects a different regime
structure.** The warm start from the frozen states converges to −6,984.0, which
is 223 units lower (ARI 0.86 against the frozen states). Seed 17 finds a level
ladder in which the smile shape moves with the level:

| K3 state | Frozen (development) | Refit, selected (seed 17) |
|---|---|---|
| 0 | calm: ATM 10.8%, skew 0.98, curvature 12.9 | ATM 10.2%, skew 0.91, curvature 13.6 |
| 1 | elevated, flat smile: 17.7%, skew 0.79, curvature 2.0 | 15.1%, skew 0.95, curvature 5.5 |
| 2 | stressed, steep skew: 22.6%, skew 1.06, curvature 4.5 | 23.4%, skew 0.89, curvature 2.6 |

The "flat smile vs steep skew" distinction disappears, so the frozen state names
do not describe the refit states.

## Key finding: the frozen K3 is a local optimum of the development likelihood

This check used development data only:

- The seed-17 parameters score −6,141.3 on development alone, above the frozen
  K3's −6,193.5.
- Running EM on development from them converges to **−6,019.2, which is 174
  log-likelihood units above the frozen model**. That optimum is the same
  level-ladder structure: ATM 10.0% / 15.2% / 23.4%; skew 0.94 / 0.95 / 0.89;
  curvature 14.0 / 5.3 / 2.6; expected durations 69 / 43 / 57 days; ARI 0.45
  against the frozen states.
- **None of 450 k-means++ restarts on development (seeds 0–449) reaches it.**
  The frozen optimum is reached from 164 of seeds 50–449.

So the k-means++ initialization never lands in the higher basin. The frozen
spec's "best of 50 restarts" is true but is not the maximum-likelihood
estimate. The same limitation may affect the other K. On development +
validation, the warm start beat every k-means++ restart for K2 and K5.

## Consequences

- `results/hmm/frozen_spec.json` (commit `5f4f22c`) freezes a local optimum.
  The K3 profile, state names and interpretation in `k_checks_v1` describe that
  local optimum.
- The `k_checks_v1` statements that the K = 3 optimum is "clearly identified",
  and the other restart-stability results, refer only to k-means++ optima.
  Criteria, residual checks and the K-selection argument should be re-examined
  with an initialization that reaches the higher basin.
- Under the protocol as approved, the primary 2025 model would have different
  regimes from the frozen model, and the frozen names would not apply.

These are pre-2025 findings, so the team can still amend the specification and
protocol without touching the holdout. See the decision recorded in the
[evaluation protocol](../../../docs/evaluation_protocol.md) §10.
