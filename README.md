# Implied Volatility Regimes with Splines and HMM

ISYE 6416 project studying SPX implied-volatility surfaces with splines and a
hidden Markov model. The study covers September 2015 through August 2025.

**Data preparation is complete.** The uploaded dataset passed full verification:
34,911,805 cleaned option observations, including 13,364,055 observations marked
for the baseline fitting sample, across 2,514 study dates.

**Spline selection and validation are complete.** The [comparison report](results/splines/comparison_v1/report/README.md)
covers 27 candidates, 170 tuning dates, 81 separate confirmation dates, and all
252 dates of 2024 validation. The [frozen specification](results/splines/frozen_spec.json)
uses a cubic 9 × 9 basis with maturity knots concentrated at the short end and
axis penalties of 1e-6. Validation pooled RMSE improved from 0.785 to 0.327
volatility percentage points; all four features passed the stability screens.
**Full-study feature generation is complete:** all 2,514 dates have been
processed using the frozen settings. The [daily feature table](results/splines/daily_features.parquet)
and [full-study report](results/splines/full_study_v1/README.md) are ready for the
HMM stage: 2,513 complete feature rows, with 2017-08-17 explicitly unsupported. The 2025 options now supply final surface-reconstruction evaluation;
no settings were retuned. HMM modeling, consolidated evaluation, and the root
runner remain to implement.

## Four project parts

| Part | Code and instructions | Status |
|---|---|---|
| 1. Data preparation | [data/preprocessing/](data/preprocessing/README.md) | Implemented and verified. |
| 2. Spline surfaces and features | [splines/](splines/README.md) | Frozen model applied to all study dates; complete feature handoff saved. |
| 3. HMM regime modeling | [hmm/](hmm/README.md) | Model frozen as K3_full ([frozen spec](results/hmm/frozen_spec.json)); refit and sensitivity runs to implement. |
| 3b. Regime-switching VAR(1) | [msvar/](msvar/README.md) | Branch `msvar-modeling`; [protocol](docs/evaluation_protocol_msvar.md); **frozen** K = 3 (calm / turbulent / crisis) in [frozen spec](results/msvar/frozen_spec.json); 2025 evaluation done: beats VAR(1) by +1.68 log-lik per date and every Gaussian HMM by +4.0 to +5.6 ([comparison](results/evaluation/comparison/README.md)). |
| 4. Evaluation and interpretation | [evaluation/](evaluation/README.md) | Organized per model (`splines/`, `gaussian_hmm/`, `msvar/`); protocols: [Gaussian HMM](docs/evaluation_protocol.md), [MS-VAR](docs/evaluation_protocol_msvar.md). Spline evaluation run (`results/evaluation/splines/eval_v1`); Gaussian HMM and MS-VAR 2025 evaluations run (`results/evaluation/*/eval_v1`); [cross-model comparison](results/evaluation/comparison/README.md). |

```mermaid
flowchart TD
    D["Data preparation"] --> S["Spline surfaces and features"]
    S --> H["HMM regime modeling"]
    H --> E["Evaluation and interpretation"]
    S -->|"Features and fit diagnostics"| E
    D -->|"Underlying returns and volatility"| E
```

The [pipeline guide](docs/pipeline.md) is the shared reference for how stages
connect. It distinguishes existing inputs and pilot outputs from the full-study
interfaces and decisions that still need agreement.

## Repository map

| Location | Purpose |
|---|---|
| [data/](data/README.md) | Verified inputs, preprocessing code, schemas, and source instructions. |
| [data/processed/](data/processed/) | 120 monthly option tables, underlying history, and quality reports; about 959 MB. |
| [data/raw/README.md](data/raw/README.md) | Shared OneDrive source and required raw files for reproduction. |
| [splines/](splines/README.md), [hmm/](hmm/README.md), [evaluation/](evaluation/README.md) | Completed spline stage and placeholders for the remaining stages. |
| [results/splines/](results/splines/README.md) | Complete daily features, frozen-model fits, diagnostics, and held-out predictions. |
| [results/hmm/](results/hmm/README.md) | Planned fitted models and dated regime outputs. |
| [results/evaluation/](results/evaluation/README.md) | Evaluation outputs, one folder per model (`splines/`, `gaussian_hmm/`, later `msvar/`, `comparison/`). |
| [docs/pipeline.md](docs/pipeline.md) | Shared input/output definitions and open decisions. |
| [Project proposal](docs/project_proposal.pdf) | Project motivation, data sources, and proposed methodology. |
| [Project guidelines](docs/project_guidelines.pdf) | Instructor's proposal and final-report requirements. |
| [requirements.txt](requirements.txt) | One shared list of Python package versions. |
| [run_pipeline.py](run_pipeline.py) | Placeholder for coordinating splines, HMM, and evaluation from prepared data. |

Historical spline pilot outputs remain in their own folders. The complete HMM
input is now available at `results/splines/daily_features.parquet`.
The HMM and evaluation result folders still contain documentation only.

## Getting started

1. Read the [pipeline guide](docs/pipeline.md), then the README for your stage.
2. Follow the [environment setup](data/preprocessing/README.md#environment-setup)
   using Python 3.12 and the root `requirements.txt`.
3. Use the committed processed data as the modeling input. Raw files are needed
   only to reproduce the completed cleaning step.

Run the first spline pilot on Linux/macOS with:

```bash
./.venv/bin/python splines/run_splines.py --month 2015-09
```

This writes to `results/splines/pilot_2015-09/` and refuses to overwrite a
nonempty folder. For a repeat experiment, pass `--output-dir` with a new path.
See the [spline guide](splines/README.md) for definitions and limitations.

The existing processed-data verifier is runnable from the repository root:

```powershell
.\.venv\Scripts\python.exe .\data\preprocessing\verify_processed.py --output-dir .\data\processed
```

On Linux/macOS, use `./.venv/bin/python` and forward slashes. See the preprocessing
guide for full reproduction instructions. The future `run_pipeline.py` should
start from prepared data; it should not automatically repeat raw preprocessing.

## Working together

Agree on shared files and feature definitions before connecting implementations.
Use the [open decisions](docs/pipeline.md#decisions-to-confirm-before-modeling)
to organize that discussion and assign ownership. Internal functions can be
designed by each stage's implementer; placeholder filenames describe intended
roles, not a required internal architecture.

Work on separate branches and review changes to shared inputs/outputs with the
downstream stage's owner. Add needed packages to the root requirements file as
code is implemented, checking compatibility with the existing environment.
Keep functions focused, avoid multiple operations compressed into one line, and
use short docstrings and useful comments. Prefer common libraries and keep
responsibilities separate across scripts.
