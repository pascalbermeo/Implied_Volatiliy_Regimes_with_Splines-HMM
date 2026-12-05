# HMM results

`hmm_v1/` (K = 1–5), `hmm_v2/` (K = 1–8) and `hmm_v3/` (full covariance, K = 1–5,
50 restarts) are HMM runs produced by `hmm/run_hmm.py` from the frozen spline
handoff. See [the HMM guide](../../hmm/README.md) for the model, file
descriptions, and results. Filtered probabilities use only past data; smoothed
probabilities and Viterbi states are retrospective.

| Item | Contents |
|---|---|
| [`frozen_spec.json`](frozen_spec.json) | Originally approved model, K3_full (commit `5f4f22c`); a local optimum. It is superseded once Amendment 1 is approved. |
| `frozen_spec_draft.json` | Historical draft with identical parameters. |
| [`k_checks_v1/`](k_checks_v1/README.md) | Development-only evidence for choosing K. |
| `hmm_v3/` | K1 baseline and K2/K5 sensitivity models for the [evaluation protocol](../../docs/evaluation_protocol.md). `frozen_spec_check.json` confirms K3_full reaches the frozen optimum. |
| [`refit_v1/`](refit_v1/README.md) | Development + validation refit; it revealed that the frozen K3 is a local optimum. |
| `hmm_v4/` | Full covariance, K = 1–5, broad initialization (k-means++, random segments, ATM-quantile). Higher optima for every K ≥ 2. |
| [`k_checks_v2/`](k_checks_v2/README.md) | Development checks at the broad-initialization optima; the team chose K4 on this basis. |
| [`frozen_spec_v2_draft.json`](frozen_spec_v2_draft.json) | **Amendment 1 draft: K4_full** (calm / uneasy / recovery / stress), from `hmm_v5_k4`. Awaiting team approval. |
| [`refit_v2_preview/`](refit_v2_preview/README.md) | Development + 2024 refit preview for the K4 draft. The full refit changes the regimes; the warm-start update keeps them. |
| [`stability_v1/`](stability_v1/README.md) | Expanding-window stability of K4 (windows ending 2018–2024). **Fails the pre-agreed rule**; only `calm` recurs. |
| `hmm_v5_k4/` | K4 only, 300 k-means++ + 300 random-segment + 1 ATM-quantile starts. It confirms the `hmm_v4` K4 optimum (log-lik −5,224.78, identical regimes; 6 of 601 starts reach it). |

All runs store 2025 rows in `regimes.parquet` and `predictive_loglik.parquet`.
Open them only through the evaluation run.
