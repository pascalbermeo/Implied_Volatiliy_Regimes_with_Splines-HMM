# Expanding-window stability of the K4 regimes (data up to 2024)

Produced by `hmm/stability_windows.py` for the draft
[K4 specification](../frozen_spec_v2_draft.json):

- **Windows:** all start on 2015-09-01 and end on 31 December of 2018–2024.
- **Search:** each window is refitted with 300 k-means++ + 300 random-segment +
  1 ATM-quantile starts, and its best fit is matched to the spec's states
  (Hungarian on means).
- **Agreement:** measured against the spec's Viterbi states on the window's own dates.
- **No 2025 row was loaded.**
- **Decision rule:** fixed in [protocol Amendment 1, A1.7](../../../docs/evaluation_protocol.md)
  **before these results were opened**.

```bash
OPENBLAS_NUM_THREADS=1 python hmm/stability_windows.py --spec results/hmm/frozen_spec_v2_draft.json \
    --seeds 300 --output-dir results/hmm/stability_v1
```

## Verdict: K4 is not defensible under the adopted rule

A state "recurs" if recall ≥ 0.6 and precision ≥ 0.6. Counted windows are those
ending 2020, 2021, 2022 and 2024; 2023 is the spec's own sample, and 2018–2019
are too short.

| State | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | Counted windows recurring (need ≥ 3) |
|---|---|---|---|---|---|---|---|---:|
| calm | – | – | ✓ | ✓ | ✓ | (✓) | – | **3** ✓ |
| uneasy | ✓ | – | – | ✓ | ✓ | (✓) | – | **2** ✗ |
| recovery | – | – | – | – | ✓ | (✓) | – | **1** ✗ |
| stress | – | – | – | – | ✓ | (✓) | – | **1** ✗ |

The `stress` state's mean term slope is +0.002 (2020), +0.022 (2021), −0.058
(2022) and +0.001 (2024). The inverted-curve signature appears only in 2022, so
the second condition also fails.

## What the windows show

| Window end | Best log-lik | Fits reaching best | ARI vs spec (4 states) | Coarse low/high agreement | Gap from spec-structure warm start |
|---:|---:|---:|---:|---:|---:|
| 2018 | −882.6 | 1/601 | 0.31 | 0.70 | 162.7 |
| 2019 | −1,329.4 | 1/601 | 0.14 | 0.57 | 108.3 |
| 2020 | −2,729.2 | 3/601 | 0.34 | 0.77 | 182.3 |
| 2021 | −3,535.1 | 1/601 | 0.48 | 0.96 | 129.2 |
| 2022 | −4,582.4 | 2/601 | 0.70 | 0.99 | 80.1 |
| 2023 | −5,224.8 | 6/601 | 1.00 | 1.00 | 0.0 |
| 2024 | −5,832.6 | 2/601 | 0.31 | 0.82 | 64.7 |

- **Which four regimes the model finds depends on which episodes the sample
  contains.** In windows ending 2020–2021, COVID is the dominant shock: one
  high state (ATM about 24–25%, 50–115-day durations) absorbs it, and the
  milder 2016 and 2018 stress periods are split elsewhere. The inverted-curve
  `stress` state appears only once the long 2022 bear market is in the sample,
  and adding 2024 reorganizes the structure again.
- **The spec's structure is far from the best partition in every other window**
  (65–182 log-likelihood units).
- **Inside each window the top optimum is consistent** (next optimum within
  1–10 units, ARI 0.51–0.99), but it is reached by only 1–3 of 601 starts.
- **Robust:** a low-volatility `calm` state with a strongly curved smile and an
  upward term structure (3 of 4 counted windows). The coarse low/high split
  agrees 0.96–0.99 in the 2021 and 2022 windows, but only 0.77–0.82 in 2020 and
  2024, so even that is only moderately stable.

## Consequence (per the adopted rule)

The four-way K4 labels are not stable enough to defend. The project moves to a
**regime-switching VAR(1) with a shared autoregressive matrix**. That model
represents the within-regime day-to-day persistence (pseudo-residual lag-1
autocorrelation about 0.9) that the Gaussian HMM leaves out, which is the
likely cause of this instability. It needs its own development selection
before 2025. The Gaussian K4 is still reported as a descriptive model, with this
instability stated.
