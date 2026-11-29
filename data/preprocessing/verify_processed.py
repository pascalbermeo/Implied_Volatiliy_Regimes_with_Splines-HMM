"""Check the saved tables before declaring the full dataset ready to use.

The numerical tables are read only. This script updates only the status and
verification results in quality/preprocessing_summary.json.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data import (
    OPTIONS_COLUMNS,
    REMOVAL_REASONS,
    SETTINGS,
    UNDERLYING_COLUMNS,
)
from validate_raw import (
    OPTION_MONTHS,
    UNDERLYING_MONTHS,
    read_json,
    sha256_file,
    write_json,
)


MAX_FILE_BYTES = 100 * 1024 * 1024
DAILY_COUNT_COLUMNS = [
    "raw_rows",
    *[f"removed_{reason}" for reason in REMOVAL_REASONS],
    "retained_rows",
    "fit_eligible_rows",
    "retained_calls",
    "retained_puts",
    "retained_am",
    "retained_pm",
    "unique_strikes",
    "unique_expirations",
]
DAILY_RANGE_COLUMNS = [
    "min_log_moneyness",
    "max_log_moneyness",
    "min_days_to_expiry",
    "max_days_to_expiry",
]
DAILY_COLUMNS = ["date", "month", "split", *DAILY_COUNT_COLUMNS, *DAILY_RANGE_COLUMNS]


def require(condition, message):
    """Raise an understandable error when a required check fails."""
    if not condition:
        raise ValueError(message)


def compare_numbers(actual, expected, label):
    """Compare calculations, allowing the small errors of floating-point math."""
    left = np.asarray(actual, dtype=float)
    right = np.asarray(expected, dtype=float)
    require(
        left.shape == right.shape
        and np.allclose(left, right, rtol=1e-10, atol=1e-12, equal_nan=True),
        f"Incorrect values in {label}.",
    )


def expected_split(dates):
    """Apply the documented chronological boundaries to a date series."""
    result = pd.Series("evaluation", index=dates.index, dtype="object")
    result.loc[dates < pd.Timestamp(SETTINGS["evaluation_start"])] = "validation"
    result.loc[dates < pd.Timestamp(SETTINGS["validation_start"])] = "development"
    result.loc[dates < pd.Timestamp(SETTINGS["study_start"])] = "lookback"
    return result


def check_dates(frame, column, label):
    """Require actual day-level dates, not text, missing dates, or timestamps."""
    dates = frame[column]
    require(str(dates.dtype) == "datetime64[ns]", f"{label}: {column} must use datetime64[ns].")
    require(dates.notna().all(), f"{label}: missing {column}.")
    require(dates.eq(dates.dt.normalize()).all(), f"{label}: {column} contains times of day.")


def check_underlying(frame):
    """Independently recalculate returns and backward-looking realized volatility."""
    label = "underlying_daily.parquet"
    require(list(frame.columns) == list(UNDERLYING_COLUMNS), f"Unexpected schema in {label}.")
    require(len(frame) > 0, f"{label} is empty.")
    check_dates(frame, "date", label)
    require(frame["date"].is_monotonic_increasing, "Underlying dates are not sorted.")
    require(not frame["date"].duplicated().any(), "Underlying dates are duplicated.")
    require(str(frame["secid"].dtype) == "int64", "Underlying security IDs must use int64.")
    require(frame["secid"].eq(108105).all(), "Unexpected underlying security ID.")
    require(
        frame["date"].ge(pd.Timestamp(SETTINGS["underlying_start"])).all()
        and frame["date"].lt(pd.Timestamp(SETTINGS["study_stop_exclusive"])).all(),
        "Underlying dates fall outside the requested history.",
    )
    for column in ["close", "vendor_return", "log_return", "realized_volatility_21d"]:
        require(str(frame[column].dtype) == "float64", f"Underlying {column} must use float64.")
    require(
        np.isfinite(frame["close"]).all() and frame["close"].gt(0).all(),
        "Underlying close prices must be finite and positive.",
    )
    vendor_returns = frame["vendor_return"].dropna()
    require(np.isfinite(vendor_returns).all(), "Underlying vendor returns contain infinite values.")
    log_returns = np.log(frame["close"]).diff()
    realized_volatility = (
        log_returns.rolling(SETTINGS["rv_window"], min_periods=SETTINGS["rv_window"])
        .std(ddof=SETTINGS["rv_ddof"])
        * np.sqrt(SETTINGS["trading_days_per_year"])
    )
    compare_numbers(frame["log_return"], log_returns, "underlying log returns")
    compare_numbers(frame["realized_volatility_21d"], realized_volatility, "trailing realized volatility")
    require(frame["split"].eq(expected_split(frame["date"])).all(), "Incorrect underlying split labels.")


def check_options(frame, month):
    """Verify one month's types, keys, inputs, and derived modeling columns."""
    label = f"options/{month}.parquet"
    require(list(frame.columns) == list(OPTIONS_COLUMNS), f"Unexpected schema in {label}.")
    check_dates(frame, "date", label)
    check_dates(frame, "expiration", label)
    start = pd.Timestamp(f"{month}-01")
    stop = start + pd.offsets.MonthBegin(1)
    require(frame["date"].ge(start).all() and frame["date"].lt(stop).all(), f"Wrong monthly dates in {label}.")
    for column, dtype in {
        "secid": "int64", "optionid": "int64", "am_settlement": "int8",
        "calendar_days_to_expiry": "int32", "days_to_expiry": "int32", "fit_eligible": "bool",
    }.items():
        require(str(frame[column].dtype) == dtype, f"{label}: {column} must use {dtype}.")
    require(frame["secid"].eq(108105).all(), f"Unexpected security ID in {label}.")
    require(frame["optionid"].gt(0).all(), f"Invalid option IDs in {label}.")
    require(not frame.duplicated(["secid", "date", "optionid"]).any(), f"Duplicate contract/date keys in {label}.")
    require(frame["option_type"].isin(["C", "P"]).all(), f"Invalid option type in {label}.")
    require(frame["am_settlement"].isin([0, 1]).all(), f"Invalid settlement flag in {label}.")

    numerical_columns = [
        "strike", "forward_price", "implied_volatility", "bid", "ask", "maturity_years",
        "log_moneyness", "bid_ask_spread", "relative_bid_ask_spread",
    ]
    for column in numerical_columns + ["volume", "open_interest"]:
        require(str(frame[column].dtype) == "float64", f"{label}: {column} must use float64.")
    require(np.isfinite(frame[numerical_columns].to_numpy()).all(), f"Missing or infinite model inputs in {label}.")
    positive_columns = ["strike", "forward_price", "implied_volatility", "bid", "ask", "maturity_years"]
    require(frame[positive_columns].gt(0).all().all(), f"Nonpositive model inputs in {label}.")
    require(frame["ask"].ge(frame["bid"]).all(), f"Crossed quotes in {label}.")
    for column in ["volume", "open_interest"]:
        observed = frame[column].dropna()
        require(
            np.isfinite(observed).all() and observed.ge(0).all() and observed.eq(np.floor(observed)).all(),
            f"Invalid optional {column} values in {label}.",
        )

    calendar_days = (frame["expiration"] - frame["date"]).dt.days
    effective_days = calendar_days - frame["am_settlement"] * SETTINGS["am_maturity_adjustment_days"]
    require(frame["calendar_days_to_expiry"].eq(calendar_days).all(), f"Incorrect calendar maturity in {label}.")
    require(frame["days_to_expiry"].eq(effective_days).all() and effective_days.gt(0).all(), f"Incorrect effective maturity in {label}.")
    compare_numbers(frame["maturity_years"], effective_days / SETTINGS["days_per_year"], f"{label} maturity_years")
    log_moneyness = np.log(frame["strike"] / frame["forward_price"])
    compare_numbers(frame["log_moneyness"], log_moneyness, f"{label} log_moneyness")
    spread = frame["ask"] - frame["bid"]
    compare_numbers(frame["bid_ask_spread"], spread, f"{label} bid_ask_spread")
    compare_numbers(frame["relative_bid_ask_spread"], spread / ((frame["ask"] + frame["bid"]) / 2), f"{label} relative spread")
    selected_side = (
        (frame["option_type"].eq("P") & frame["strike"].lt(frame["forward_price"]))
        | (frame["option_type"].eq("C") & frame["strike"].ge(frame["forward_price"]))
    )
    eligible = (
        effective_days.between(SETTINGS["min_days_to_expiry"], SETTINGS["max_days_to_expiry"])
        & log_moneyness.abs().le(SETTINGS["max_abs_log_moneyness"] + SETTINGS["moneyness_tolerance"])
        & selected_side
    )
    require(frame["fit_eligible"].eq(eligible).all(), f"Incorrect fitting eligibility in {label}.")
    require(frame["split"].eq(expected_split(frame["date"])).all(), f"Incorrect split labels in {label}.")


def summarize_options(frame):
    """Build a small daily summary directly from a saved options table."""
    counts = frame.assign(
        retained_calls=frame["option_type"].eq("C"),
        retained_puts=frame["option_type"].eq("P"),
        retained_am=frame["am_settlement"].eq(1),
        retained_pm=frame["am_settlement"].eq(0),
    )
    return counts.groupby("date").agg(
        retained_rows=("optionid", "size"),
        fit_eligible_rows=("fit_eligible", "sum"),
        retained_calls=("retained_calls", "sum"),
        retained_puts=("retained_puts", "sum"),
        retained_am=("retained_am", "sum"),
        retained_pm=("retained_pm", "sum"),
        unique_strikes=("strike", "nunique"),
        unique_expirations=("expiration", "nunique"),
        min_log_moneyness=("log_moneyness", "min"),
        max_log_moneyness=("log_moneyness", "max"),
        min_days_to_expiry=("days_to_expiry", "min"),
        max_days_to_expiry=("days_to_expiry", "max"),
    )


def check_source_manifest(output_dir, summary):
    """Check recorded source identities and counts without accessing raw files."""
    manifest_path = output_dir / "quality/source_manifest.csv"
    validation_path = output_dir / "quality/raw_validation.json"
    require(manifest_path.is_file() and validation_path.is_file(), "The source manifest or raw-validation report is missing.")
    manifest_hash = sha256_file(manifest_path)
    require(manifest_hash == summary["source_manifest_sha256"], "The source manifest changed after preparation.")
    validation = read_json(validation_path)
    require(validation.get("status") == "passed", "Raw validation did not pass.")
    require(validation.get("source_manifest_sha256") == manifest_hash, "Raw validation refers to another manifest.")
    manifest = pd.read_csv(manifest_path)
    expected_columns = ["dataset", "month", "source_file", "sha256", "bytes", "expected_rows"]
    require(list(manifest.columns) == expected_columns, "Unexpected source-manifest schema.")
    require(not manifest.duplicated(["dataset", "month"]).any(), "Duplicate source-manifest entries.")
    expected_pairs = {
        *[("options", month) for month in OPTION_MONTHS],
        *[("forwards", month) for month in OPTION_MONTHS],
        *[("underlying", month) for month in UNDERLYING_MONTHS],
    }
    require(set(zip(manifest["dataset"], manifest["month"])) == expected_pairs, "Source-manifest months are incomplete or unexpected.")
    require(validation.get("source_count") == len(manifest), "Raw-validation source count does not match the manifest.")
    for column in ["bytes", "expected_rows"]:
        require(pd.api.types.is_integer_dtype(manifest[column]) and manifest[column].gt(0).all(), f"Invalid source-manifest {column}.")
    require(manifest["sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all(), "Invalid source checksums in the manifest.")
    for dataset, group in manifest.groupby("dataset"):
        require(int(group["expected_rows"].sum()) == validation["expected_rows"][dataset], f"Inconsistent {dataset} source totals.")
    return manifest


def check_daily_report(daily, underlying, option_summaries, manifest, summary):
    """Reconcile exclusions and saved observations across every study date."""
    require(list(daily.columns) == DAILY_COLUMNS, "Unexpected daily-summary schema.")
    daily["date"] = pd.to_datetime(daily["date"], errors="raise")
    require(daily["date"].notna().all() and not daily["date"].duplicated().any(), "Missing or duplicated daily-summary dates.")
    require(daily["date"].is_monotonic_increasing, "Daily-summary dates are not sorted.")
    expected_dates = underlying.loc[underlying["date"].ge(pd.Timestamp(SETTINGS["study_start"])), "date"]
    require(list(daily["date"]) == list(expected_dates), "The daily summary must include every underlying study date, including zero-row dates.")
    require(daily["month"].eq(daily["date"].dt.strftime("%Y-%m")).all(), "Incorrect monthly labels in the daily summary.")
    require(daily["split"].eq(expected_split(daily["date"])).all(), "Incorrect split labels in the daily summary.")
    for column in DAILY_COUNT_COLUMNS:
        require(pd.api.types.is_integer_dtype(daily[column]) and daily[column].ge(0).all(), f"Daily {column} must contain nonnegative integer counts.")
    removed_columns = [f"removed_{reason}" for reason in REMOVAL_REASONS]
    require(daily["raw_rows"].eq(daily[removed_columns].sum(axis=1) + daily["retained_rows"]).all(), "Daily raw counts do not reconcile with removals and retained rows.")
    actual = pd.concat(option_summaries).sort_index()
    require(actual.index.isin(expected_dates).all(), "Saved options contain dates absent from the underlying table.")
    actual = actual.reindex(pd.DatetimeIndex(daily["date"]))
    observed_count_columns = [column for column in DAILY_COUNT_COLUMNS if column in actual.columns]
    actual[observed_count_columns] = actual[observed_count_columns].fillna(0)
    for column in observed_count_columns:
        require(np.array_equal(daily[column].to_numpy(), actual[column].to_numpy()), f"Daily {column} does not match saved options.")
    for column in DAILY_RANGE_COLUMNS:
        compare_numbers(daily[column], actual[column], f"daily {column}")

    monthly_raw = daily.groupby("month")["raw_rows"].sum().reindex(OPTION_MONTHS, fill_value=0)
    expected_raw = manifest.loc[manifest["dataset"].eq("options")].set_index("month")["expected_rows"].reindex(OPTION_MONTHS)
    require(np.array_equal(monthly_raw.to_numpy(), expected_raw.to_numpy()), "Monthly raw counts do not match the source manifest.")
    totals = summary["totals"]
    for column in ["raw_rows", "retained_rows", "fit_eligible_rows"]:
        require(totals[column] == int(daily[column].sum()), f"Incorrect total {column} in the preparation summary.")
    require(set(totals["removed"]) == set(REMOVAL_REASONS), "Unexpected exclusion categories in the summary.")
    for reason in REMOVAL_REASONS:
        require(totals["removed"][reason] == int(daily[f"removed_{reason}"].sum()), f"Incorrect total removals for {reason}.")


def verify_processed(output_dir=Path("processed")):
    """Verify all full-study outputs and mark their summary verified or failed."""
    output_dir = Path(output_dir)
    summary_path = output_dir / "quality/preprocessing_summary.json"
    summary = {}
    loaded_summary = False
    try:
        require(summary_path.is_file(), "No preparation summary found. Run preparation first.")
        summary = read_json(summary_path)
        require(isinstance(summary, dict), "The preparation summary must be a JSON object.")
        loaded_summary = True
        # A failed verification may be retried. Every recorded file and value is
        # checked again, so restoring a missing file does not require preparation.
        require(summary.get("status") in {"prepared", "verified", "failed"}, "Preparation has not completed successfully.")
        require(summary.get("settings") == SETTINGS, "Saved preparation settings differ from the current scripts.")
        require(summary.get("expected_months") == list(OPTION_MONTHS), "The summary does not cover the complete study period.")
        manifest = check_source_manifest(output_dir, summary)
        expected_paths = {
            *[f"options/{month}.parquet" for month in OPTION_MONTHS],
            "underlying_daily.parquet", "quality/daily_summary.csv",
        }
        records = summary["files"]
        require(len(records) == len(expected_paths), "Incorrect number of prepared files in the summary.")
        require({record["path"] for record in records} == expected_paths, "Unexpected or missing prepared files in the summary.")
        actual_options = {path.relative_to(output_dir).as_posix() for path in (output_dir / "options").rglob("*.parquet")}
        require(actual_options == {f"options/{month}.parquet" for month in OPTION_MONTHS}, "Missing or stale extra option Parquet files.")
        file_records = {record["path"]: record for record in records}
        for relative_path, record in file_records.items():
            path = output_dir / relative_path
            require(path.is_file(), f"Missing prepared file: {relative_path}.")
            size = path.stat().st_size
            require(size <= MAX_FILE_BYTES, f"{relative_path} exceeds 100 MiB. Split this output into smaller partitions and regenerate the preparation package before uploading it to GitHub.")
            require(size == record["bytes"], f"File size changed: {relative_path}.")
            require(sha256_file(path) == record["sha256"], f"Checksum mismatch: {relative_path}.")

        underlying = pd.read_parquet(output_dir / "underlying_daily.parquet")
        check_underlying(underlying)
        require(len(underlying) == file_records["underlying_daily.parquet"]["rows"], "Incorrect saved underlying row count.")
        expected_underlying = manifest.loc[manifest["dataset"].eq("underlying")].set_index("month")["expected_rows"].reindex(UNDERLYING_MONTHS)
        actual_underlying = underlying.groupby(underlying["date"].dt.strftime("%Y-%m")).size().reindex(UNDERLYING_MONTHS, fill_value=0)
        require(np.array_equal(actual_underlying.to_numpy(), expected_underlying.to_numpy()), "Underlying monthly row counts do not match the source manifest.")
        option_summaries = []
        for month in OPTION_MONTHS:
            relative_path = f"options/{month}.parquet"
            frame = pd.read_parquet(output_dir / relative_path)
            check_options(frame, month)
            require(len(frame) == file_records[relative_path]["rows"], f"Incorrect saved row count: {relative_path}.")
            option_summaries.append(summarize_options(frame))
        daily = pd.read_csv(output_dir / "quality/daily_summary.csv")
        require(len(daily) == file_records["quality/daily_summary.csv"]["rows"], "Incorrect saved daily-summary row count.")
        check_daily_report(daily, underlying, option_summaries, manifest, summary)
        zero_fit_dates = daily.loc[daily["fit_eligible_rows"].eq(0), "date"].dt.strftime("%Y-%m-%d").tolist()
        summary["status"] = "verified"
        summary["verification"] = {
            "checks_passed": [
                "expected files and monthly coverage", "file hashes and sizes",
                "column schemas and types", "unique contract/date keys",
                "finite inputs and valid quotes", "maturity, moneyness, and spread formulas",
                "fitting eligibility and chronological splits", "underlying returns and trailing volatility",
                "daily and monthly row reconciliation", "100 MiB output-file limit",
            ],
            "zero_fit_dates": zero_fit_dates,
            "zero_fit_date_count": len(zero_fit_dates),
        }
        write_json(summary_path, summary)
        return summary
    except Exception as error:
        message = str(error).replace(str(output_dir.resolve()), "processed")
        # A wrong --output-dir must not create files, especially inside raw/.
        # Preserve unreadable summaries rather than replacing their contents.
        if loaded_summary:
            summary["status"] = "failed"
            summary["verification"] = {"checks_passed": [], "error": message}
            write_json(summary_path, summary)
        raise ValueError(f"Processed-data verification failed: {message}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("processed"))
    args = parser.parse_args()
    try:
        summary = verify_processed(args.output_dir)
    except (ValueError, OSError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(f"Verification passed: {summary['totals']['retained_rows']:,} cleaned option observations.")
    if summary["verification"]["zero_fit_date_count"]:
        print("Some dates have no fitting-eligible observations; see the verification report before modeling.")


if __name__ == "__main__":
    main()
