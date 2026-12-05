# Refit sensitivity preview for the draft MS-VAR spec (Phase 5)

Produced by `msvar/refit_model.py` with the draft
[frozen_spec_draft.json](../frozen_spec_draft.json) (`--allow-draft`), on
development + 2024 (2015-09 to 2024-12). **No 2025 row was loaded.** After the
freeze is approved, the same command is rerun with the frozen spec into
`results/msvar/refit_v1/`; the parameters are identical, so the numbers will match.

```bash
OPENBLAS_NUM_THREADS=1 python msvar/refit_model.py --spec results/msvar/frozen_spec_draft.json --allow-draft \
    --seeds 300 --output-dir results/msvar/refit_preview
```

| Model | Parameter set | Log-lik (dev + 2024) | ARI vs frozen regimes | ρ(A) |
|---|---|---:|---:|---:|
| K3 MS-VAR | no refit (primary) | 3,938.2 | 1 | 0.991 |
| K3 MS-VAR | parameter update | 3,947.2 | 0.93 | 0.992 |
| K3 MS-VAR | full refit (601/601 starts reach it) | 3,947.2 | 0.92 | 0.992 |
| VAR(1) | no refit | 574.9 | — | 0.987 |
| VAR(1) | update = full refit (OLS) | 587.4 | — | 0.987 |

- **Adding 2024 does not change the regimes.** The warm-start update and the
  broad full refit reach the same optimum (0.01 log-likelihood apart), and
  every one of 601 starts finds it. Both agree with the frozen regimes at ARI
  0.92–0.93. By contrast, the Gaussian HMM refits reorganized the regimes
  (ARI 0.31–0.45).
- **Profiles barely move.**
  - `calm`: share 72 → 70%, shock sd (log ATM) 0.053 → 0.051, duration 13 d.
  - `turbulent`: 26 → 28%, shock sd 0.108 → 0.107, duration 5.3–5.5 d.
  - `crisis`: 1.6 → 1.8%, shock sd 0.210 → 0.215, duration 8.1 → 6.0–6.8 d.

  The crisis regime moves most because it rests on few days; 2024 adds the
  August 2024 spike.

Files: `candidates.csv`, `state_comparison.csv`, `models_no_refit.npz`,
`models_update.npz`, `models_full_refit.npz`, `run.json`.
