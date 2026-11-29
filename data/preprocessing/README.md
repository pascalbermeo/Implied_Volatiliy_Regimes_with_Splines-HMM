# Preprocessing

These scripts validate the source exports, prepare the complete study, and verify
the saved outputs. They read local files; they do not download data, change the
raw exports, upload results, or run Git commands.

## Scripts

| Script | Responsibility |
|---|---|
| `validate_raw.py` | Check all 363 source batches, their hashes, compressed sizes, headers, and JSON metadata; save the source manifest. |
| `prepare_data.py` | Read and reconcile the source rows, clean and join monthly options, and prepare underlying history. |
| `verify_processed.py` | Check saved file hashes, schemas, keys, values, formulas, fitting flags, splits, and daily/monthly counts. |
| `run_preprocessing.py` | Run those three stages in order and stop on the first error. |

The [data guide](../README.md) defines the cleaning rules and output
columns. The [raw-source guide](../raw/README.md) identifies the required
exports and their folder layout. Each script also supports `--help`.

## Environment setup

Use **Python 3.12** with the versions pinned in the repository-root
[requirements.txt](../../requirements.txt). This is the shared dependency list
for the project; add new Python packages there as other components are implemented.
NumPy and Pandas handle the numerical tables; PyArrow reads and writes Parquet.
Keep all four scripts together because they import functions from each other.

Run the commands below from the **repository's top-level folder**. If you already
have a Python 3.12 virtual environment, reuse it instead of creating another one.

Windows PowerShell, with Python 3.12 installed through the Python Install Manager:

```powershell
pymanager exec -V:3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

With the legacy Windows launcher and Python 3.12 installed, the first command can
instead be `py -3.12 -m venv .venv`. The pinned environment does not support Python
3.10. No environment activation is needed when using the explicit Python paths.

On Linux or macOS with Python 3.12 installed:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Verify the committed processed data

No raw files are needed for this check. From the repository's top-level folder:

```powershell
.\.venv\Scripts\python.exe .\data\preprocessing\verify_processed.py --output-dir .\data\processed
```

On Linux/macOS, use `./.venv/bin/python` and forward slashes for the paths.
Successful verification prints:

```text
Verification passed: 34,911,805 cleaned option observations.
```

Verification reads the numerical tables without changing them. It updates the
status and verification results in `quality/preprocessing_summary.json`; a
failure records the error there and exits unsuccessfully.

The full uploaded dataset has already passed this verifier. Re-running it is
useful after a new download or transfer. Keep `.gitattributes` in the repository:
its `data/processed/** -text` rule preserves the exact bytes used by the stored
checksums, including the CSV reports.

## Reproduce preprocessing outside the repository

Download the source files described in the [raw-source guide](../raw/README.md).
Keep the original `.csv.gz` files and matching `.csv.gz.json` files unchanged.
For example, the chosen raw directory must contain
`study_2016_2025/options/2015-09.csv.gz` and its JSON sidecar.

Choose a new, empty output directory outside the repository. Replace the example
Windows paths below with your own paths; spaces are supported inside quotes.
Run this command from the repository's top-level folder:

```powershell
.\.venv\Scripts\python.exe .\data\preprocessing\run_preprocessing.py --raw-dir "D:\Project Data\raw" --output-dir "D:\Project Data\processed_rebuilt"
```

This processes all 363 source batches and creates the monthly option tables,
underlying table, and four quality files. Raw and output directories must be
separate and must not be nested inside each other.

To keep the original standalone workflow, copy the four `.py` files from
`data/preprocessing/` and `requirements.txt` from the repository root into your
external working folder beside `raw/`.
Using a Python environment with the pinned dependencies, run
`python run_preprocessing.py --output-dir processed_rebuilt` from that folder.
Without arguments, the scripts use `raw/` and `processed/` relative to the
current working directory, not relative to the scripts' location.

## Run individual stages when diagnosing a problem

Use the same raw and output paths for the first two stages, then verify that
output directory. These commands are an alternative to the runner, not extra
steps to run after a successful complete run:

```powershell
.\.venv\Scripts\python.exe .\data\preprocessing\validate_raw.py --raw-dir "D:\Project Data\raw" --output-dir "D:\Project Data\processed_rebuilt"
.\.venv\Scripts\python.exe .\data\preprocessing\prepare_data.py --raw-dir "D:\Project Data\raw" --output-dir "D:\Project Data\processed_rebuilt"
.\.venv\Scripts\python.exe .\data\preprocessing\verify_processed.py --output-dir "D:\Project Data\processed_rebuilt"
```

The runner checks the output directory before validation. It refuses to overwrite
existing prepared tables or mix them with unrelated files. If a run stops after
writing some tables, retain the error message and choose a new output directory
for the corrected rerun. Partial outputs are not automatically deleted.

Standalone raw validation rewrites its two quality reports in the chosen output
directory. Use it for a new reproduction directory; use standalone verification
to check the committed dataset.

## Review the result

`quality/preprocessing_summary.json` must report `"status": "verified"`.
Preparation records `in_progress` while running and `prepared` on completion;
verification changes that status to `verified` or `failed`. Inspect the daily
counts and any zero-fitting-date warnings before using a rebuilt dataset.

The verifier checks the stated preparation rules and source-based coverage. It
does not establish that a particular spline basis is numerically suitable on
every date. Model fitting and its diagnostics belong to the next stage.

Reproduction can produce different Parquet bytes across software environments;
each run records its own output hashes and package versions. Preserve the
reports generated with a dataset rather than copying reports from another run.
