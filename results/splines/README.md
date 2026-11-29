# Spline results

This folder is reserved for outputs from [the spline stage](../../splines/README.md).
It currently contains documentation only.

Planned contents are daily surface fits with their basis specifications and
settings, fit diagnostics, held-out option predictions, and
`daily_features.parquet` for the HMM stage. The feature schema is a proposal for
review; other filenames and formats remain open.

See the [pipeline guide](../../docs/pipeline.md#proposed-handoff-splines-to-hmm)
before writing or consuming outputs. Keep the verified option tables in
`data/processed/`; do not copy them into this results folder.
