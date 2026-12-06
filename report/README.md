# Project report

The report is maintained in LaTeX. Open [main.pdf](main.pdf) to read the latest
committed version, and edit the relevant files in `sections/` to revise it.
Compile `main.tex`, which includes all sections and figures. The current version
has **7 main-content pages plus 1 page of references**, within the eight-page
limit excluding references and appendices.

## Files

| File or folder | Purpose |
|---|---|
| `main.tex` | Formatting, title, authors, section order and figure packages. |
| `sections/` | Introduction, methods, results, conclusion and references. |
| `figures/*.pdf` | Six report figures; these are inputs to the LaTeX build. |
| `figures/*_provenance.json` | Figure input paths/hashes, model versions and plotted values. |
| `scripts/` | Optional figure regeneration from saved repository outputs. |
| `main.pdf` | Committed report preview; refresh after changing the source. |

## Compile and refresh the PDF

Install a LaTeX distribution with pdfLaTeX and `latexmk`, such as TeX Live.
The source uses `fontenc`, `lmodern`, `geometry`, `fancyhdr`, `titlesec`,
`enumitem`, `amsmath`, `graphicx`, `booktabs`, `caption`, `placeins` and `hyperref`.
These are LaTeX dependencies, separate from Python's `requirements.txt`.
All figure PDFs are committed, so compilation does not require Python or run
any models. References use `thebibliography`; no BibTeX step is needed.

From the repository root, run in PowerShell:

```powershell
cd .\report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
if ($LASTEXITCODE -eq 0) { Copy-Item .\build\main.pdf .\main.pdf -Force }
```

The first command enters the report folder. `latexmk` builds the PDF and repeats
LaTeX as needed to resolve citations and cross-references. The final command
refreshes the tracked preview only if compilation succeeds. Review `main.pdf`,
then commit it together with the source and any changed figure files.

On Linux/macOS, from the repository root:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex && cp build/main.pdf main.pdf
```

Build intermediates remain ignored under `build/`; `main.pdf` and figure PDFs
are intentionally tracked. The tracked PDF is a snapshot, not automatically
updated by editing `.tex` files. References begin on a separate page so the
main-content page count is easy to verify.

## Figure sources and optional regeneration

Figures use saved results from repository commit
`f723064ce2c25890153a5ed51e63a38f68de2922`; their provenance files record the
exact source hashes. Historical profiles and timelines use development-fitted
models; the 2025 comparisons use the primary HMM refit through 2024 and the
primary MS-VAR development fit. Captions identify retrospective versus filtered
inference, aggregation, uncertainty and sample sizes.

| Figure | Source or calculation |
|---|---|
| `surface_examples.pdf` | Vector composition of saved surface and slice PDFs in `results/splines/surface_pictures/`; clipped label repaired. |
| `residual_acf.pdf` | Predictive pseudo-residual diagnostics from frozen HMM/MS-VAR parameters and saved development features. |
| `regime_timeline.pdf` | Saved development-fitted, full-history Viterbi paths and ATM IV. |
| `regime_profiles.pdf` | Arithmetic feature means on the same 2,096 valid development dates by each model's Viterbi states. |
| `evaluation_scores.pdf` | Saved paired 2025 predictive scores and April filtered MS-VAR probabilities. |
| `forward_rv_2025.pdf` | Saved 2025 forward-RV means and lag-21 Newey-West standard errors; 144 complete windows. |

Regeneration is optional. From the repository root, with the project's Python
environment active:

```powershell
python report/scripts/build_surface_acf.py
python report/scripts/build_regime_figures.py
python report/scripts/build_evaluation_figures.py
```

The surface-composition script additionally requires PyMuPDF (`python -m pip
install PyMuPDF`). It is only a report-figure preparation tool; it is not needed
to build the report or run the statistical pipeline. The scripts reuse saved
outputs and frozen parameters: they do not fit models, clean data, or write
outside `report/`. Rebuild the LaTeX PDF after regenerating figures. If source
results change, review the numeric tables and prose as well; regenerating plots
does not update those automatically.

## Revision checks

The Overleaf draft was imported without changing its original contents. The
current revision corrects result aggregation labels, harmonizes regime means,
clarifies initialization/selection and parameter policies, and adds six figures
and citations. Numeric statements and figure data were checked against the
saved results; no models were refitted. The report was built with `latexmk`
4.86 and pdfLaTeX (pdfTeX 1.40.26), with no unresolved citations, references or
layout warnings, and all eight rendered pages were visually reviewed.
