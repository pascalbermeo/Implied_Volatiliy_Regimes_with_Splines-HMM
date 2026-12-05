# MS-VAR stability study and selection outcome (Phase 4)

Produced by `msvar/stability_windows.py` (K = 2–4). Each window starts on
2015-09-01 and ends on 31 December of 2018–2024. Each was refitted with
300 k-means++ + 300 random-segment + 1 ATM-quantile starts, and the best fit
was matched to the development fit (Hungarian on long-run levels). The 2023
window is the development fit itself. **No 2025 row was loaded.** The rule is
[protocol §4](../../../docs/evaluation_protocol_msvar.md), approved before any MS-VAR fit.

```bash
OPENBLAS_NUM_THREADS=1 python msvar/stability_windows.py --run-dir results/msvar/msvar_v1 --states 2 3 4 \
    --seeds 300 --output-dir results/msvar/stability_v1
```

## Selection rule outcome: K = 3

| K | Test 1: estimable | Test 2: stable (recurrences in counted windows) | Test 3: beats VAR(1) on 2024 (mean / NW SE) | Eligible | 2024 ll/date |
|---:|---|---|---|---|---:|
| 2 | yes (601/601) | **yes** (4/4, 4/4) | yes (+1.24 per date, 9.7 SE) | yes | 2.149 |
| 3 | yes (601/601) | **yes** (4/4, 4/4, 4/4) | yes (+1.40 per date, 9.9 SE) | yes | **2.305** |
| 4 | **no** (next optimum 1.3 lower, ARI 0.63) | **no** (4/4, 2/4, 2/4, 4/4) | yes (+1.41 per date, 10.0 SE) | no | 2.322 |

- **Choice:** K3 has the highest 2024 score among eligible models.
- **Tie-break not triggered:** K3 beats K2 by +0.156 per date with a Newey–West
  SE of 0.039 (ratio 4.0, bootstrap SE 0.035), so the "within 1 SE, choose the
  smaller K" rule does not apply. Details are in `selection_test3.csv`.

## Stability detail

| Window end | K2 ARI vs dev | K3 ARI vs dev | K4 ARI vs dev | K3 starts reaching best |
|---:|---:|---:|---:|---:|
| 2018 | 0.50 | 0.59 | 0.50 | 463/601 |
| 2019 | 0.46 | 0.48 | 0.52 | 580/601 |
| 2020 | 0.95 | 0.86 | 0.44 | 601/601 |
| 2021 | 0.95 | 0.88 | 0.42 | 601/601 |
| 2022 | 0.93 | 0.91 | 0.85 | 601/601 |
| 2024 | 0.96 | 0.92 | 0.92 | 601/601 |

- K3 recall is 0.96–1.00 and precision 0.88–1.00 for every regime in every
  counted window.
- Before COVID (windows ending 2018–2019) the crisis regime has too few days,
  as expected; those windows are not counted.
- **Contrast with the Gaussian HMM.** Its K4 recurred for only one regime
  (`results/hmm/stability_v1/`), and its development + 2024 refit changed the
  regimes (ARI 0.31). Here the 2024 window agrees with the development fit at
  ARI 0.92.

## The selected K = 3 regimes (development; proposed names for team confirmation)

| Regime | Proposed name | Share | Daily shock sd (log ATM) | Mean ATM IV | Realized vol | Expected duration | Typical dates |
|---|---|---:|---:|---:|---:|---:|---|
| 0 | **calm** | 71% | 0.053 | 13.1% | 12.1% | 13 d | 94% of 2017, 93% of 2023 |
| 1 | **turbulent** | 27% | 0.108 | 20.9% | 21.7% | 5.5 d | Oct–Dec 2018, Apr–Jul 2020, Feb–Sep 2022 (59% of 2022) |
| 2 | **crisis** | 1.6% | 0.210 | 43.9% | 55.4% | 8 d | Feb 2018, 24 Dec 2018, 27 Feb – 2 Apr 2020, Sep 2020 |

- **Transitions form a ladder:** calm ↔ turbulent ↔ crisis. Calm rarely jumps
  straight to crisis (0.1% a day), and crisis exits only to turbulent (12.3% a
  day, never directly to calm).
- **What the regimes measure:** how violently the volatility surface moves day
  to day. The slow drift in IV level is carried by the shared A (ρ ≈ 0.99).
  They are shock regimes, not multi-month level phases.
