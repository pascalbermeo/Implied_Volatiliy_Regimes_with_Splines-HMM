# Protocol: regime-switching VAR(1) (MSIH-VAR) and its 2025 evaluation

**Status: FROZEN 2026-12-05.** K3 MS-VAR (`calm`, `turbulent`, `crisis`) is in
[`results/msvar/frozen_spec.json`](../results/msvar/frozen_spec.json)
(SHA-256 `fd19ee8e8e056968d9e836f21f017a6fb66803fa02f25a8d2199d0e512014457`).
§4–§6 were approved by the project team.

History:
- The model definition, selection rule (§4) and refit policy (§5) were
  **approved by the project team on 2026-12-05**, as part of the MS-VAR plan,
  before any MS-VAR model was fitted.
- The evaluation details (§6–§7) were confirmed at the freeze (2026-12-05).

Branch: `msvar-modeling`. The Gaussian HMM protocol is
[evaluation_protocol.md](evaluation_protocol.md); this file never edits it.

## 1. Integrity rules

1. **No 2025 observation enters fitting, selection, checks or freezing.**
   Every script on this branch loads data only up to 2024-12-31, except the
   single evaluation run in Phase 7.
2. The Gaussian HMM's 2025 run is also held. Both models are evaluated once,
   together, after this model's specification is frozen and committed
   (Gaussian HMM protocol, Amendment 1, A1.8).
3. Rules in §4–§5 are applied exactly as written. Any change needs a dated
   amendment recorded here before the affected results are opened.
4. Analyses not listed here are exploratory and labelled that way.
   Retrospective outputs (smoothed probabilities, Viterbi paths) are never
   presented as real-time signals. Associations are not causal claims.

## 2. Model

The input is the four spline features, y_t = (log ATM level, downside skew,
curvature, term slope). They are standardized with the development mean and sd
(identical to the Gaussian HMM transform in `results/hmm/frozen_spec.json`).

```text
y_t = c_{s_t} + A · y_{t-1} + e_t,    e_t ~ N(0, Σ_{s_t}),    s_t a K-state first-order Markov chain
```

- **A (4×4) is shared across regimes.** Each regime has its own intercept c_k
  and full covariance Σ_k. The regime's long-run level is
  μ_k = (I − A)⁻¹ c_k.
- **The likelihood is conditional on the first observation.** One time step is
  one trading date in the handoff.
- **Missing date (2017-08-17).** That date and the following date contribute no
  emission likelihood (density 1). The following date is used only as the lag
  for the next one. No imputation, and separated dates are never treated as
  adjacent.
- **Stationarity.** The eigenvalues of A are reported. A spectral radius ≥ 1
  is flagged; no constraint is imposed unless the team decides one.
- **Parameter count:** 16 (A) + K·(4 + 10) (c_k, Σ_k) + K(K − 1) (transitions)
  + (K − 1) (start).

## 3. Estimation

- **EM (expectation–conditional maximization).**
  - E-step: scaled forward–backward on the regime-conditional VAR densities.
  - M-step: given Σ_k, solve jointly for (c_1, …, c_K, A) by weighted GLS.
    Then update Σ_k (covariance floor 1e-6) and the transitions.
  - Converged when the log-likelihood changes by less than 1e-6. The
    log-likelihood must not decrease (tested).
- **Broad initialization for every K:** 300 k-means++ seeds, 300 random-segment
  seeds (geometric block lengths, mean 40 days) and 1 ATM-quantile start. Each
  start gives a hard labelling. A pooled OLS with regime intercepts then sets
  A, c_k and Σ_k. The highest development log-likelihood is kept.
- **State order:** ascending long-run log-ATM level μ_k[0].

## 4. Selection rule (approved 2026-12-05, before fitting)

Candidates are K = 1–4, where K = 1 is the plain VAR(1). A model with
K ∈ {2, 3, 4} is **eligible** only if it passes all three tests:

1. **Estimable.**
   - Its best development optimum is reached by at least 2 of the 601 starts.
   - The next distinct optimum (≥ 1 log-likelihood unit lower) is either at
     least 10 units lower, or has an adjusted Rand index of at least 0.8 with
     the best (Viterbi, development).
2. **Stable.** In expanding windows from 2015-09-01 to 31 December, with the
   counted windows ending 2020, 2021, 2022 and 2024:
   - each state recurs in at least 3 of the 4 counted windows;
   - a state recurs when, after Hungarian matching to the development fit,
     recall ≥ 0.6 and precision ≥ 0.6 against the development fit's Viterbi
     states on that window's dates.

   Windows ending 2018 and 2019 are reported but not counted. The 2023 window
   is the development sample.
3. **Predictive.** On 2024 (validation), its one-step predictive
   log-likelihood beats the plain VAR(1). Measured as paired daily differences,
   mean / Newey–West SE (lag 21) must be ≥ 1.

**Choice.**
- Among eligible K, pick the highest 2024 predictive log-likelihood. If two are
  within 1 paired Newey–West SE, choose the smaller K.
- **If none is eligible**, the plain VAR(1) is the model, and regime fits are
  reported as descriptive only.

**Diagnostic, not a decision criterion:** pseudo-residual lag-1 autocorrelation,
compared with the Gaussian HMM's 0.86–0.94.

State names are chosen after the outcome, from the development profiles
(μ_k, shock volatility from Σ_k, and episodes), and confirmed by the team.

## 5. Refit policy (approved 2026-12-05)

- **Primary: no refit.** The frozen development parameters score 2025. The
  forward recursion runs from 2015-09 and conditions on 2024.
- **Sensitivity 1: parameter update.** EM warm-started from the frozen
  parameters on development + validation.
- **Sensitivity 2: full refit** on development + validation with the §3 broad
  initialization. Its ARI with the frozen states is reported.

## 6. 2025 evaluation (confirmed at freeze, 2026-12-05)

- **Primary metric:** one-step predictive log-likelihood on the 165 evaluation
  dates (2025-01-02 to 2025-08-29).
- **Key comparison:** MS-VAR(K\*) against the plain VAR(1). Do the regimes add
  predictive value beyond the dynamics?
- **Secondary comparisons:** against the Gaussian HMM K3 (pre-registered), K4
  (exploratory) and K1 (no regimes, no dynamics).
- **Uncertainty:** paired daily differences with Newey–West SE (lag 21) and a
  moving-block bootstrap (21-day blocks, 4,000 replications, seed 6416).
  Reading: < 1 SE no detectable difference, 1–2 SE weak, > 2 SE clear.
- **Secondary analyses:**
  - filtered regime shares, switches and profiles in 2025, compared with the
    development profiles;
  - forward 21-day realized volatility by filtered state (prospective), with
    Newey–West SEs;
  - retrospective profiles, transitions, episodes and μ_k, labelled
    retrospective.
- **Splines:** surface errors come from the shared `evaluation/splines/`.

## 7. Outputs and code layout

| Path | Contents |
|---|---|
| `msvar/` | Model, EM, inference, runners, checks, stability, freeze and refit scripts |
| `tests/test_msvar.py` | Brute-force likelihood check, EM monotonicity, K = 1 equals OLS VAR(1), simulated recovery, missing-date rule |
| `results/msvar/msvar_v1/` | Development fits K = 1–4, with 2024 scores |
| `results/msvar/checks_v1/` | Development checks |
| `results/msvar/stability_v1/` | Expanding-window study and the §4 outcome |
| `results/msvar/frozen_spec.json` | Frozen specification (Phase 5) |
| `evaluation/msvar/` → `results/evaluation/msvar/eval_v1/` | 2025 evaluation (Phase 7) |

`hmm/`, `evaluation/common/` and `evaluation/splines/` are read-only from this branch.

## 8. Phases and approvals

| Phase | Work | Approval |
|---|---|---|
| 0 | This protocol | Rules approved 2026-12-05 |
| 1 | Build and test `msvar/` | — |
| 2 | Development fits K = 1–4 | — |
| 3 | Development checks | — |
| 4 | Stability study; apply §4 | **Team confirms the outcome and state names** |
| 5 | Freeze, plus refit sensitivity fits | **Team approves the freeze** |
| 6 | Evaluation code | — |
| 7 | Merge, then one 2025 run for both models | **Team gives the go-ahead** |

## Phase record

- **Phases 1–3 (2026-12-05).** `msvar/` built and tested
  (`tests/test_msvar.py`). Development fits are in `results/msvar/msvar_v1/`
  and checks in `results/msvar/checks_v1/`. Pseudo-residual lag-1
  autocorrelation is −0.17 to 0.00 at K = 3, against 0.86–0.94 for the
  Gaussian HMM.
- **Phase 4 (2026-12-05): §4 applied as written.**
  - K2: estimable, stable, predictive → eligible.
  - K3: estimable, stable, predictive → eligible.
  - K4: not estimable, not stable → ineligible.
  - **Selected K = 3:** highest 2024 score among eligible models. Its lead over
    K2 is +0.156 per date (4.0 Newey–West SE), so the smaller-K tie-break does
    not apply.
  - Proposed regime names: `calm`, `turbulent`, `crisis`.
  - Details: [stability_v1](../results/msvar/stability_v1/README.md).
  - **Confirmed by the project team on 2026-12-05:** K = 3, with regimes `calm` (0), `turbulent` (1) and `crisis` (2).

- **Phase 5, draft (2026-12-05).**
  - Draft spec: [`results/msvar/frozen_spec_draft.json`](../results/msvar/frozen_spec_draft.json),
    written by `msvar/freeze_model.py`. Its development log-likelihood
    recomputes exactly.
  - Refit preview: [`results/msvar/refit_preview/`](../results/msvar/refit_preview/README.md).
    The parameter update and the full refit reach the same optimum (601/601
    starts), with ARI 0.92–0.93 against the frozen regimes.
  - **Awaiting freeze approval** of:
    1. the draft spec as the frozen K3 MS-VAR;
    2. the refit policy in §5, unchanged (no refit primary; update and full
       refit as sensitivity analyses);
    3. the §6 evaluation details as written.

    On approval:
    - write `results/msvar/frozen_spec.json` (`--status frozen`);
    - rerun the refit into `results/msvar/refit_v1/` with the frozen spec;
    - commit;
    - Phase 6 then builds `evaluation/msvar/`.

- **Phase 5, approved (2026-12-05).** The project team approved the freeze
  (draft spec, the unchanged §5 refit policy, and §6 as written).
  - Frozen spec: `results/msvar/frozen_spec.json`, with parameters identical to the draft.
  - Refit sensitivity sets: rerun with the frozen spec into
    [`results/msvar/refit_v1/`](../results/msvar/refit_v1/README.md). Numbers are identical to the preview.
  - Committed with this protocol in `fb955d4` ("modeling and freezing specs", branch `msvar-modeling`).
- **Phase 6 (2026-12-05).** `evaluation/msvar/` was implemented (`tests/test_evaluation_msvar.py`).
  - A 2024 dry run (`--target-split validation`, git-ignored under
    `results/evaluation/msvar/dry_run/`) loads nothing after 2024-12-31. It
    reproduces the Phase 2 2024 scores (K3 − VAR(1) = +1.396 per date, 9.9 NW SE).
  - The 2025 run is refused without `--open-holdout` and a clean git tree.
  - **Next: Phase 7.** Merge with `hmm-modeling` (after its evaluation
    branch is merged there). With the team's go-ahead, run both 2025
    evaluations once, then build `evaluation/comparison/`.

- **Phase 7 (2026-12-05).** The team's go-ahead was given in chat.
  - `model-evaluation` (with the Gaussian HMM 2025 run, `28c9b30`) was merged
    into this branch (`0665e24`).
  - The MS-VAR 2025 run was produced once, on a clean tree with
    `--open-holdout`, into [`results/evaluation/msvar/eval_v1/`](../results/evaluation/msvar/eval_v1/README.md).
  - **Primary result:** MS-VAR K3 (no_refit) minus VAR(1) is +1.676 per date
    (NW SE 0.552, ratio 3.0, clear difference). The update and full-refit
    sensitivity sets agree (ratio 2.8).
  - Secondary comparisons against the Gaussian HMMs are in
    [`results/evaluation/comparison/eval_v1/`](../results/evaluation/comparison/README.md):
    +4.0 to +5.6 per date, all clear.

## Amendments

*None.*
