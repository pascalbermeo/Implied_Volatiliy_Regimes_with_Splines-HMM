# Refit sensitivity sets for the frozen MS-VAR (protocol §5)

Produced by `msvar/refit_model.py` with the frozen
[frozen_spec.json](../frozen_spec.json) (SHA-256 `fd19ee8e…4457`), on
development + 2024. These are the parameter sets the 2025 evaluation uses:

- `models_no_refit.npz`: primary;
- `models_update.npz`: sensitivity 1;
- `models_full_refit.npz`: sensitivity 2.

Each file holds K3_msih and the VAR(1) comparison model K1_msih.

```bash
OPENBLAS_NUM_THREADS=1 python msvar/refit_model.py --seeds 300 --output-dir results/msvar/refit_v1
```

The results are identical to the [preview](../refit_preview/README.md). The
update and the full refit reach the same optimum (601/601 starts) and agree
with the frozen regimes at ARI 0.93 and 0.92. **No 2025 row was loaded.**
