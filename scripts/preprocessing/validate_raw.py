"""Check the full-study source files before any cleaning takes place.

Only the monthly files in study_2016_2025 are inputs. Pilot exports and other
exploratory files are deliberately ignored. This script never changes raw data.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import tempfile
from datetime import date
from pathlib import Path


STUDY_START = "2015-09-01"
STUDY_STOP = "2025-09-01"  # Exclusive: the last study month is August 2025.
UNDERLYING_START = "2015-06-01"
SECID = 108105
STUDY_FOLDER = "study_2016_2025"


def _months_between(start, stop):
    """Return YYYY-MM labels from the first month through the month before stop."""
    current = date.fromisoformat(start)
    end = date.fromisoformat(stop)
    months = []
    while current < end:
        months.append(current.strftime("%Y-%m"))
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return months


OPTION_MONTHS = _months_between(STUDY_START, STUDY_STOP)
UNDERLYING_MONTHS = _months_between(UNDERLYING_START, STUDY_STOP)

# These are the columns used by preparation. The CSV must also match its own
# complete sidecar header, which can include additional unused vendor columns.
REQUIRED_COLUMNS = {
    "options": [
        "secid", "date", "optionid", "exdate", "cp_flag", "strike_price",
        "best_bid", "best_offer", "volume", "open_interest",
        "impl_volatility", "am_settlement", "contract_size", "ss_flag",
    ],
    "forwards": [
        "secid", "date", "expiration", "amsettlement", "forwardprice",
    ],
    "underlying": ["secid", "date", "close", "return"],
}
SOURCE_MONTHS = {
    "underlying": UNDERLYING_MONTHS,
    "forwards": OPTION_MONTHS,
    "options": OPTION_MONTHS,
}
TABLE_PREFIXES = {
    "underlying": "secprd",
    "forwards": "fwdprd",
    "options": "opprcd",
}


def sha256_file(path):
    """Hash a file in small blocks instead of loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    """Read a JSON object from a UTF-8 file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {Path(path).name}.")
    return data


def write_json(path, data):
    """Replace a JSON report only after its new contents are fully written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def source_path(raw_dir, dataset, month):
    """Locate one expected monthly file without accepting arbitrary paths."""
    if dataset not in SOURCE_MONTHS:
        raise ValueError(f"Unknown source dataset: {dataset!r}.")
    if month not in SOURCE_MONTHS[dataset]:
        raise ValueError(f"Unexpected source month for {dataset}: {month!r}.")
    raw_dir = Path(raw_dir).resolve()
    path = raw_dir / STUDY_FOLDER / dataset / f"{month}.csv.gz"
    if not path.resolve().is_relative_to(raw_dir):
        raise ValueError("A source file points outside the raw directory.")
    return path


def _month_bounds(month):
    start = date.fromisoformat(month + "-01")
    if start.month == 12:
        stop = date(start.year + 1, 1, 1)
    else:
        stop = date(start.year, start.month + 1, 1)
    return start, stop


def _check_sidecar(metadata, dataset, month, relative_name):
    """Check that the saved metadata describes the expected source snapshot."""
    start, stop = _month_bounds(month)
    expected_batch = {
        "dataset": dataset,
        "schema": "optionm_all",
        "table": TABLE_PREFIXES[dataset] + month[:4],
        "secid": SECID,
        "start": start.isoformat(),
        "stop": stop.isoformat(),
        "file": f"{dataset}/{month}.csv.gz",
    }
    batch = metadata.get("batch")
    if not isinstance(batch, dict):
        raise ValueError(f"Missing batch metadata for {relative_name}.")
    for key, expected in expected_batch.items():
        if batch.get(key) != expected:
            raise ValueError(
                f"Unexpected sidecar batch field {key!r} for {relative_name}."
            )

    rows = metadata.get("rows")
    size = metadata.get("compressed_bytes")
    if type(rows) is not int or rows <= 0:
        raise ValueError(f"Invalid sidecar row count for {relative_name}.")
    if type(size) is not int or size <= 0:
        raise ValueError(f"Invalid sidecar byte count for {relative_name}.")
    checksum = metadata.get("sha256")
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
        raise ValueError(f"Invalid sidecar SHA-256 for {relative_name}.")

    columns = metadata.get("columns")
    if not isinstance(columns, list) or not columns:
        raise ValueError(f"Missing sidecar columns for {relative_name}.")
    if not all(isinstance(column, str) for column in columns):
        raise ValueError(f"Invalid sidecar column names for {relative_name}.")
    if len(columns) != len(set(columns)):
        raise ValueError(f"Duplicate sidecar column names for {relative_name}.")
    missing = sorted(set(REQUIRED_COLUMNS[dataset]) - set(columns))
    if missing:
        raise ValueError(f"Missing required columns in {relative_name}: {missing}.")

    # Counts are checked against actual CSV rows during preparation. Here we
    # check that the metadata itself is consistent, without parsing 40m rows.
    if "daily_counts" in metadata:
        daily_counts = metadata["daily_counts"]
        if not isinstance(daily_counts, dict) or not daily_counts:
            raise ValueError(f"Invalid sidecar daily counts for {relative_name}.")
        for day, count in daily_counts.items():
            try:
                observation_date = date.fromisoformat(day)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid sidecar observation date for {relative_name}."
                ) from error
            if day != observation_date.isoformat() or not start <= observation_date < stop:
                raise ValueError(f"Sidecar date outside its batch in {relative_name}.")
            if type(count) is not int or count <= 0:
                raise ValueError(f"Invalid sidecar daily count for {relative_name}.")
        if sum(daily_counts.values()) != rows:
            raise ValueError(f"Sidecar daily counts do not sum to rows in {relative_name}.")


def _write_manifest(path, records):
    """Write the ordered list of validated sources as a small CSV report."""
    columns = ["dataset", "month", "source_file", "sha256", "bytes", "expected_rows"]
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def validate_raw(raw_dir=Path("raw"), output_dir=Path("processed")):
    """Validate all 363 source batches and save their integrity manifest.

    A passed result confirms source checksums, sizes, headers and metadata. It
    does not claim the observations are clean; prepare_data performs that work.
    """
    raw_dir = Path(raw_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if raw_dir == output_dir or raw_dir.is_relative_to(output_dir) or output_dir.is_relative_to(raw_dir):
        raise ValueError("Raw and output directories must be separate, non-nested folders.")
    if not raw_dir.is_dir():
        raise ValueError("Raw directory does not exist; provide --raw-dir containing the source exports.")

    quality_dir = output_dir / "quality"
    if not quality_dir.resolve().is_relative_to(output_dir):
        raise ValueError("The quality directory must stay inside the output directory.")
    quality_dir.mkdir(parents=True, exist_ok=True)
    validation_path = quality_dir / "raw_validation.json"
    manifest_path = quality_dir / "source_manifest.csv"
    records = []
    expected_rows = {dataset: 0 for dataset in SOURCE_MONTHS}
    # Invalidate any earlier passed status before starting a fresh validation.
    write_json(validation_path, {"status": "running"})

    try:
        for dataset, months in SOURCE_MONTHS.items():
            folder = raw_dir / STUDY_FOLDER / dataset
            expected_names = {f"{month}.csv.gz" for month in months}
            actual_names = {path.name for path in folder.glob("*.csv.gz")}
            missing = sorted(expected_names - actual_names)
            unexpected = sorted(actual_names - expected_names)
            if missing or unexpected:
                raise ValueError(
                    f"Unexpected {dataset} batch inventory. Missing: {missing}; extra: {unexpected}."
                )
            expected_sidecars = {name + ".json" for name in expected_names}
            actual_sidecars = {path.name for path in folder.glob("*.csv.gz.json")}
            if actual_sidecars != expected_sidecars:
                raise ValueError(
                    f"The {dataset} folder must have exactly one JSON sidecar per expected monthly file."
                )

            for month in months:
                path = source_path(raw_dir, dataset, month)
                relative_name = path.relative_to(raw_dir).as_posix()
                sidecar = path.with_name(path.name + ".json")
                if not sidecar.resolve().is_relative_to(raw_dir):
                    raise ValueError(f"Sidecar points outside raw data: {relative_name}.")
                metadata = read_json(sidecar)
                _check_sidecar(metadata, dataset, month, relative_name)
                size = path.stat().st_size
                if size != metadata["compressed_bytes"]:
                    raise ValueError(f"Compressed byte count mismatch for {relative_name}.")
                checksum = sha256_file(path)
                if checksum != metadata["sha256"].lower():
                    raise ValueError(f"SHA-256 mismatch for {relative_name}; restore the original source file.")
                with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
                    header = next(csv.reader(handle), None)
                if header != metadata["columns"]:
                    raise ValueError(f"CSV header does not match its sidecar for {relative_name}.")
                records.append({
                    "dataset": dataset,
                    "month": month,
                    "source_file": relative_name,
                    "sha256": checksum,
                    "bytes": size,
                    "expected_rows": metadata["rows"],
                })
                expected_rows[dataset] += metadata["rows"]

        _write_manifest(manifest_path, records)
        result = {
            "status": "passed",
            "source_manifest_sha256": sha256_file(manifest_path),
            "source_count": len(records),
            "expected_rows": expected_rows,
        }
        write_json(validation_path, result)
        return result
    except Exception:
        # Avoid leaving a stale "passed" report if a source is incomplete or
        # changed. Error details go to the terminal, not into personal paths.
        write_json(validation_path, {"status": "failed", "source_count": len(records)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed"))
    args = parser.parse_args()
    try:
        result = validate_raw(args.raw_dir, args.output_dir)
    except (OSError, ValueError, csv.Error, EOFError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Validated {result['source_count']} source files. Cleaning has not run yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
