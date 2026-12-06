# Project report

LaTeX source imported from `ISYE6416_Project_Report.zip`. The six original
`.tex` files retain their contents and lowercase `sections/` paths.

## Files

| File | Purpose |
|---|---|
| `main.tex` | Document formatting, title, authors, and section order. Compile this file. |
| `sections/introduction.tex` | Introduction. |
| `sections/methods.tex` | Data and methods. |
| `sections/results.tex` | Results and tables. |
| `sections/conclusion.tex` | Conclusion and limitations. |
| `sections/references.tex` | Manually formatted references; no BibTeX step is needed. |

## Build the PDF

Install a LaTeX distribution with pdfLaTeX and `latexmk`, such as TeX Live.
The document uses `fontenc`, `lmodern`, `geometry`, `fancyhdr`, `titlesec`,
`enumitem`, and `hyperref`. These are LaTeX dependencies, separate from the
repository's Python `requirements.txt`.

From the repository root, run in PowerShell:

```powershell
cd .\report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

On Linux/macOS, use `cd report` followed by the same `latexmk` command.
The PDF is `report/build/main.pdf` (relative to the repository root).
`latexmk` repeats compilation as needed to resolve table references.
The `build/` folder and other generated LaTeX files are ignored by Git.

Edit the relevant section files and compile `main.tex` to check the whole
document. Compilation does not run preprocessing or any modeling code.
The imported draft has no external figure dependencies. When adding existing
repository plots, use paths relative to `report/`, such as `../results/...`,
and load LaTeX's `graphicx` package in `main.tex`.

## Import checks

All six imported `.tex` files were verified byte-for-byte against the ZIP.
The unchanged source compiled to four pages with `latexmk` 4.86 and pdfLaTeX
(pdfTeX 1.40.26). The final log had no warnings or unresolved references, and
all four pages were visually checked. These checks cover import and rendering,
not a review of the report's scientific claims.
