# Regime-switching VAR(1) (MSIH-VAR)

Branch `msvar-modeling`. Protocol: [docs/evaluation_protocol_msvar.md](../docs/evaluation_protocol_msvar.md).

```text
y_t = c_{s_t} + A · y_{t-1} + e_t,    e_t ~ N(0, Σ_{s_t})
```

There is one shared autoregressive matrix A, with regime-specific intercepts
and covariances. The inputs are the same four standardized spline features as
the Gaussian HMM (`hmm/`). This replaces the Gaussian HMM, whose
within-regime serial correlation made its regimes unstable (see
`results/hmm/stability_v1/`).

| File | Responsibility |
|---|---|
| `model.py` | Parameters, emission densities (with the missing-date rule), forward/backward via `hmm.gaussian_hmm`, Viterbi, long-run levels, save/load |
| `estimation.py` | ECM algorithm (weighted GLS for c and A, then covariances) and the three labelling starts: k-means++, random segments, ATM-quantile |
| `run_msvar.py` | Phase 2: fit K = 1–4 on development with the broad search; 2024 scores; rule test 1 |
| `check_states.py` | Phase 3: criteria, forecast pseudo-residuals, optima, profiles, episodes, nesting |
| `stability_windows.py` | Phase 4: expanding windows and rule test 2 |
| `freeze_model.py` | Phase 5: write the draft or frozen specification with provenance and rule evidence |
| `refit_model.py` | Phase 5: no-refit, warm-start update and full-refit parameter sets on development + 2024 |

**Conventions:**
- The likelihood is conditional on the first date.
- The missing date 2017-08-17 and the date after it contribute no emission.
- Every script on this branch loads rows up to 2024-12-31 only.
- Tests: `python3 -m unittest tests.test_msvar` (brute-force likelihood, OLS
  equivalence for K = 1, simulated recovery, EM monotonicity, missing-date rule).

```bash
OPENBLAS_NUM_THREADS=1 python msvar/run_msvar.py --output-dir results/msvar/msvar_v1
python msvar/check_states.py --run-dir results/msvar/msvar_v1 --output-dir results/msvar/checks_v1
OPENBLAS_NUM_THREADS=1 python msvar/stability_windows.py --run-dir results/msvar/msvar_v1 --output-dir results/msvar/stability_v1
```

Phase 5 adds `freeze_model.py` (frozen spec) and `refit_model.py` (refit
sensitivity sets). The 2025 evaluation code is in
[`evaluation/msvar/`](../evaluation/msvar/run_evaluation.py).

Results index: [results/msvar/README.md](../results/msvar/README.md).
