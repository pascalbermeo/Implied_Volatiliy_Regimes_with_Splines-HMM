# MS-VAR development fits (Phase 2)

Produced by `msvar/run_msvar.py` (protocol: [evaluation_protocol_msvar.md](../../../docs/evaluation_protocol_msvar.md)).

- **Model:** MSIH-VAR(1), y_t = c_s + A y_{t-1} + e_t with e_t ~ N(0, Σ_s) and a shared A.
- **Candidates:** K = 1 (plain VAR(1)) to 4.
- **Search:** 300 k-means++ + 300 random-segment + 1 ATM-quantile starts per K.
- **Data:** fitted on development (2015-09 to 2023-12), scored on 2024.
  **Rows after 2024-12-31 were never loaded.** The standardization equals the
  Gaussian HMM's.

```bash
OPENBLAS_NUM_THREADS=1 python msvar/run_msvar.py --seeds 300 --output-dir results/msvar/msvar_v1
```

| K | Parameters | Dev log-lik | BIC | Starts reaching best | Next optimum (gap, ARI) | Estimable (rule test 1) | 2024 ll/date | ρ(A) | Longest expected duration |
|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| 1 | 30 | 345.7 | −462 | 1/1 | — | — | 0.909 | 0.987 | — |
| 2 | 47 | 2,881.8 | −5,404 | **601/601** | none | **yes** | 2.149 | 0.991 | 21 d |
| 3 | 66 | 3,357.3 | −6,210 | **601/601** | none | **yes** | 2.305 | 0.991 | 13 d |
| 4 | 87 | 3,516.7 | −6,368 | 221/601 | 1.3 lower, ARI 0.63 | **no** | 2.322 | 0.989 | 40 d |

For reference, the Gaussian HMM's best 2024 score was −3.29 per date (K4).

- **Adding dynamics changes the picture completely.** Even the plain VAR(1)
  beats every Gaussian HMM by about 4.2 log-likelihood units per day on 2024.
- **K2 and K3 are perfectly identified.** All 601 starts reach the same optimum.
- **K4 fails rule test 1.** A different structure lies 1.3 units below its best (ARI 0.63).
- **ρ(A) ≈ 0.99.** The dynamics are close to a unit root, as anticipated.

Files: `candidates.csv`, `fits.csv` (all starts), `state_profiles.csv`,
`models.npz`, and `regimes.parquet` and `predictive_loglik.parquet`
(development and 2024 only), plus `run.json`.
