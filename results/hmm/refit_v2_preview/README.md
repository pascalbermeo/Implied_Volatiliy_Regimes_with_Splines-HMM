# Refit preview for the draft K4 specification (development + 2024)

This is a preview run made before team approval (`--allow-draft`), so that the
team can see whether the four K4 regimes survive adding 2024 to the fit.

- **Spec:** [`frozen_spec_v2_draft.json`](../frozen_spec_v2_draft.json).
- **K1 baseline:** from `hmm_v4`.
- **Starts:** a warm start plus k-means++ seeds 0–299, random-segment seeds
  0–299 and one ATM-quantile start.
- **No 2025 row was read or summarized.** `regimes.parquet` and
  `predictive_loglik.parquet` contain 2025 rows; open them only in the
  evaluation run.

```bash
python hmm/refit_model.py --spec results/hmm/frozen_spec_v2_draft.json --sensitivity-run results/hmm/hmm_v4 \
    --comparison-models K1_full --seeds 300 --allow-draft --output-dir results/hmm/refit_v2_preview
```

| Fit on 2015-09 to 2024-12 | Log-lik | ARI vs frozen K4 | ATM order kept |
|---|---:|---:|---|
| Frozen development parameters | −6,053.3 | 1 | yes |
| Parameter update (warm start only; computed separately, not saved here) | −5,897.3 | 0.97 | yes |
| Full refit, best of 602 (segments seed 162) | −5,832.6 | 0.31 | no |

- **The full refit selects a different regime structure.** After matching,
  "recovery" has ATM 21.6% and "stress" 19.9%, so the frozen names do not fit.
- **The full-refit optimum is poorly identified.** Of the five next-best fits
  (within 4.9 units), two disagree with the best (ARI 0.54 and 0.59).
- **The development K4 optimum still stands.** The full-refit structure
  re-estimated on development reaches −5,242.5, which is below the frozen −5,224.8.
- **The warm-start parameter update keeps the frozen regimes:** ATM 11.0 /
  12.7 / 16.7 / 24.3%, durations 46 / 36 / 44 / 30 days.

See Amendment 1 (A1.3) in the [evaluation protocol](../../../docs/evaluation_protocol.md),
which proposes no-refit as primary, with the parameter update and the full
refit as sensitivity analyses.
