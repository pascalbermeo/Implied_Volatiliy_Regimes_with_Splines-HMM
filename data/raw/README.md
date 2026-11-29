# Raw-data source

The original exports are available in the team's
[shared OneDrive folder](https://gtvault-my.sharepoint.com/:f:/g/personal/tnoe3_gatech_edu/IgDLqeHxqX8WR5pka3QiMJV0AQa0136Nwb9gF9R7sBbbQNo?e=wm7j5d).
Access follows the folder's sharing permissions; contact the project team if
access is unavailable.

Keep an unchanged copy of the downloaded `raw/` folder outside the Git checkout.
Only this README belongs in the repository's `data/raw/` folder. The raw exports
are needed to reproduce cleaning; the committed cleaned data can be verified
and used for modeling without downloading them again.

## Required inputs

Preserve the following structure relative to your external `raw/` folder:

| Folder | Monthly `.csv.gz` files | Period |
|---|---:|---|
| `study_2016_2025/options/` | 120 | September 2015–August 2025 |
| `study_2016_2025/forwards/` | 120 | September 2015–August 2025 |
| `study_2016_2025/underlying/` | 123 | June 2015–August 2025 |

Each monthly file must keep its accompanying `.csv.gz.json` file. For example,
`options/2015-09.csv.gz` must remain beside `options/2015-09.csv.gz.json`.
There are **363 numerical source files and 363 required JSON sidecars**.
Despite the `study_2016_2025` folder name, the option study begins in 2015.

The sidecars provide source hashes, compressed sizes, column headers, expected
rows, and available daily counts used by validation. They are required even
though they are not numerical model inputs. Pilot exports, exploratory listings,
and other extra files in the shared folder are not read by this pipeline.

## Reproducing the data

Download the source files manually; the scripts do not download data or require
OneDrive credentials. Supply the path to the external `raw/` folder through
`--raw-dir`, and choose a separate new output folder with `--output-dir`.
The scripts read the originals without changing them.

Follow the [preprocessing instructions](../../scripts/preprocessing/README.md)
for the four-script workflow. The [data documentation](../README.md) describes
the cleaning rules, saved columns, and verified study totals.
