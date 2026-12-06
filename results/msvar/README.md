# MS-VAR results

| Folder | Phase | Contents |
|---|---|---|
| [`msvar_v1/`](msvar_v1/README.md) | 2 | Development fits for K = 1–4 with 2024 scores. K2 and K3 are fully identified; K4 is not. |
| [`checks_v1/`](checks_v1/README.md) | 3 | Development checks. Serial correlation is fixed; the regimes are shock regimes. |
| [`stability_v1/`](stability_v1/README.md) | 4 | Expanding-window stability. **Selection rule outcome: K = 3** (calm / turbulent / crisis), confirmed by the team. |
| [`frozen_spec.json`](frozen_spec.json) | 5 | **Frozen K3 MS-VAR** (calm / turbulent / crisis), team-approved 2026-12-05. |
| [`frozen_spec_draft.json`](frozen_spec_draft.json) | 5 | Historical draft with identical parameters. |
| [`refit_preview/`](refit_preview/README.md) | 5 | Refit preview with the draft spec. |
| [`refit_v1/`](refit_v1/README.md) | 5 | Refit sensitivity parameter sets with the frozen spec (used by the evaluation). |

No result here uses any 2025 observation. The single 2025 evaluation will be
written to `results/evaluation/msvar/eval_v1/` after the freeze.
