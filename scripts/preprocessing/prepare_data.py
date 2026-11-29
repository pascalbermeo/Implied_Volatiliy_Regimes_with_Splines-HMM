"""Prepare the complete SPX study locally, without changing the raw exports."""

import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

from validate_raw import (
    OPTION_MONTHS,
    UNDERLYING_MONTHS,
    read_json,
    sha256_file,
    source_path,
    write_json,
)


# These fitting choices select a baseline sample; they do not delete other
# observations that pass the basic cleaning rules.
SETTINGS = {
    "study_start": "2015-09-01",
    "study_stop_exclusive": "2025-09-01",
    "underlying_start": "2015-06-01",
    "validation_start": "2024-01-01",
    "evaluation_start": "2025-01-01",
    "strike_divisor": 1000.0,
    "am_maturity_adjustment_days": 1,
    "days_per_year": 365,
    "min_days_to_expiry": 7,
    "max_days_to_expiry": 365,
    "max_abs_log_moneyness": 0.30,
    "moneyness_tolerance": 1e-12,
    "fit_selection": "OTM puts K<F; calls K>=F",
    "rv_window": 21,
    "rv_ddof": 1,
    "trading_days_per_year": 252,
}

REMOVAL_REASONS = [
    "duplicate_identical",
    "invalid_required_fields",
    "nonstandard_contract",
    "invalid_iv",
    "invalid_quotes",
    "invalid_maturity",
    "missing_forward",
]

OPTIONS_COLUMNS = [
    "secid", "date", "optionid", "expiration", "option_type", "am_settlement",
    "strike", "forward_price", "implied_volatility", "bid", "ask", "volume",
    "open_interest", "calendar_days_to_expiry", "days_to_expiry",
    "maturity_years", "log_moneyness", "bid_ask_spread",
    "relative_bid_ask_spread", "fit_eligible", "split",
]

UNDERLYING_COLUMNS = [
    "secid", "date", "close", "vendor_return", "log_return",
    "realized_volatility_21d", "split",
]


def assign_split(dates):
    """Assign fixed chronological periods, including the initial lookback."""
    split = pd.Series("development", index=dates.index)
    split.loc[dates < SETTINGS["study_start"]] = "lookback"
    split.loc[dates >= SETTINGS["validation_start"]] = "validation"
    split.loc[dates >= SETTINGS["evaluation_start"]] = "evaluation"
    return split


def check_observation_month(dates, month):
    """Reject missing dates or observations stored in the wrong monthly file."""
    start = pd.Timestamp(month + "-01")
    stop = start + pd.offsets.MonthBegin(1)
    valid = dates.notna() & (dates >= start) & (dates < stop)
    if not valid.all():
        raise ValueError(f"Observation dates do not match the {month} batch.")


def valid_integer(values):
    """Identify positive integer identifiers before converting their types."""
    return np.isfinite(values) & (values > 0) & (values % 1 == 0)


def load_validated_manifest(output_dir):
    """Require successful validation and its unchanged source inventory."""
    quality = output_dir / "quality"
    validation = read_json(quality / "raw_validation.json")
    manifest_path = quality / "source_manifest.csv"
    if validation.get("status") != "passed":
        raise ValueError("Run validate_raw.py successfully before preparing data.")
    if sha256_file(manifest_path) != validation["source_manifest_sha256"]:
        raise ValueError("The source inventory changed. Run validate_raw.py again.")
    manifest = pd.read_csv(manifest_path, dtype={"month": str})
    expected = set()
    for dataset in ["options", "forwards", "underlying"]:
        months = UNDERLYING_MONTHS if dataset == "underlying" else OPTION_MONTHS
        expected.update((dataset, month) for month in months)
    actual = set(zip(manifest["dataset"], manifest["month"]))
    if actual != expected or len(manifest) != len(expected):
        raise ValueError("The source inventory does not cover the complete study.")
    return manifest


def read_source(raw_dir, manifest, dataset, month):
    """Read one verified source and reconcile its actual row and date counts."""
    entry = manifest.loc[
        (manifest["dataset"] == dataset) & (manifest["month"] == month)
    ].iloc[0]
    path = source_path(raw_dir, dataset, month)
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Source changed after validation: {dataset}/{month}")
    frame = pd.read_csv(path, low_memory=False)
    if len(frame) != int(entry["expected_rows"]):
        raise ValueError(f"Source row count differs from its report: {path.name}")
    metadata = read_json(Path(str(path) + ".json"))
    daily_counts = metadata.get("daily_counts")
    if daily_counts is not None:
        actual_counts = frame["date"].value_counts().sort_index().to_dict()
        if actual_counts != daily_counts:
            raise ValueError(f"Daily counts differ from the source report: {path.name}")
    return frame


def prepare_underlying(raw_dir, manifest):
    """Combine index history and calculate trailing, past-only context fields."""
    monthly_tables = []
    for month in UNDERLYING_MONTHS:
        frame = read_source(raw_dir, manifest, "underlying", month)
        frame = frame[["secid", "date", "close", "return"]].copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        check_observation_month(frame["date"], month)
        for column in ["secid", "close", "return"]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        valid = (frame["secid"] == 108105) & np.isfinite(frame["close"])
        valid = valid & (frame["close"] > 0)
        if not valid.all():
            raise ValueError(f"Invalid underlying identifier or closing price: {month}")
        monthly_tables.append(frame)

    underlying = pd.concat(monthly_tables, ignore_index=True)
    underlying = underlying.sort_values("date").reset_index(drop=True)
    if underlying.duplicated(["secid", "date"]).any():
        raise ValueError("Underlying prices contain duplicate security/date keys.")
    underlying["secid"] = underlying["secid"].astype("int64")
    underlying = underlying.rename(columns={"return": "vendor_return"})
    underlying["vendor_return"] = underlying["vendor_return"].where(
        np.isfinite(underlying["vendor_return"])
    )

    # Keep the supplied return. Log changes in the index close are a separate
    # measure, used here for the explicitly defined trailing volatility series.
    underlying["log_return"] = np.log(underlying["close"]).diff()
    rolling = underlying["log_return"].rolling(
        SETTINGS["rv_window"], min_periods=SETTINGS["rv_window"]
    )
    underlying["realized_volatility_21d"] = rolling.std(ddof=SETTINGS["rv_ddof"])
    underlying["realized_volatility_21d"] *= np.sqrt(SETTINGS["trading_days_per_year"])
    underlying["split"] = assign_split(underlying["date"])
    return underlying[UNDERLYING_COLUMNS]


def prepare_forwards(forwards, month):
    """Validate the small forward table before a settlement-specific join."""
    frame = forwards.rename(columns={
        "amsettlement": "am_settlement",
        "forwardprice": "forward_price",
    }).copy()
    columns = ["secid", "date", "expiration", "am_settlement", "forward_price"]
    frame = frame[columns]
    for column in ["date", "expiration"]:
        frame[column] = pd.to_datetime(frame[column], errors="raise")
    check_observation_month(frame["date"], month)
    for column in ["secid", "am_settlement", "forward_price"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    valid = (frame["secid"] == 108105) & frame["am_settlement"].isin([0, 1])
    valid = valid & frame["expiration"].notna()
    valid = valid & np.isfinite(frame["forward_price"]) & (frame["forward_price"] > 0)
    if not valid.all():
        raise ValueError(f"Invalid forward identifiers, settlement, or prices: {month}")
    keys = ["secid", "date", "expiration", "am_settlement"]
    if frame.duplicated(keys).any():
        raise ValueError(f"Forward keys are not unique in {month}; inspect the source.")
    frame["secid"] = frame["secid"].astype("int64")
    frame["am_settlement"] = frame["am_settlement"].astype("int8")
    return frame


def exclude_rows(frame, keep, reason, daily):
    """Apply one rule and count only the rows removed at this particular step."""
    keep = keep.fillna(False)
    counts = frame.loc[~keep].groupby("date").size()
    daily["removed_" + reason] = counts.reindex(daily.index, fill_value=0)
    return frame.loc[keep].copy()


def fitting_sample(frame):
    """Select the proposed baseline without discarding other cleaned records."""
    maturity_ok = frame["days_to_expiry"].between(
        SETTINGS["min_days_to_expiry"], SETTINGS["max_days_to_expiry"]
    )
    limit = SETTINGS["max_abs_log_moneyness"] + SETTINGS["moneyness_tolerance"]
    moneyness_ok = frame["log_moneyness"].abs() <= limit
    put = (frame["option_type"] == "P") & (frame["strike"] < frame["forward_price"])
    call = (frame["option_type"] == "C") & (frame["strike"] >= frame["forward_price"])
    return maturity_ok & moneyness_ok & (put | call)


def complete_daily_summary(daily, frame, month):
    """Keep a coverage row even when a date has no usable option observations."""
    grouped = frame.groupby("date")
    daily["retained_rows"] = grouped.size().reindex(daily.index, fill_value=0)
    daily["fit_eligible_rows"] = grouped["fit_eligible"].sum().reindex(daily.index, fill_value=0)
    categories = {
        "retained_calls": frame["option_type"] == "C",
        "retained_puts": frame["option_type"] == "P",
        "retained_am": frame["am_settlement"] == 1,
        "retained_pm": frame["am_settlement"] == 0,
    }
    for name, mask in categories.items():
        daily[name] = frame.loc[mask].groupby("date").size().reindex(daily.index, fill_value=0)
    daily["unique_strikes"] = grouped["strike"].nunique().reindex(daily.index, fill_value=0)
    daily["unique_expirations"] = grouped["expiration"].nunique().reindex(daily.index, fill_value=0)
    for column in ["log_moneyness", "days_to_expiry"]:
        daily["min_" + column] = grouped[column].min().reindex(daily.index)
        daily["max_" + column] = grouped[column].max().reindex(daily.index)
    daily.index.name = "date"
    daily = daily.reset_index()
    daily.insert(1, "month", month)
    daily.insert(2, "split", assign_split(daily["date"]))
    return daily


def prepare_options_month(options, forwards, underlying_dates, month):
    """Clean one complete month; return its modeling table and exclusion counts."""
    frame = options.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["exdate"] = pd.to_datetime(frame["exdate"], errors="raise")
    check_observation_month(frame["date"], month)

    available_dates = pd.DatetimeIndex(underlying_dates)
    if not frame["date"].isin(available_dates).all():
        raise ValueError(f"Some option dates have no underlying observation: {month}")
    month_dates = available_dates[available_dates.strftime("%Y-%m") == month]
    daily = pd.DataFrame(index=month_dates.sort_values().unique())
    daily["raw_rows"] = frame.groupby("date").size().reindex(daily.index, fill_value=0)

    frame = exclude_rows(frame, ~frame.duplicated(), "duplicate_identical", daily)
    numeric_columns = [
        "secid", "optionid", "am_settlement", "strike_price", "impl_volatility",
        "best_bid", "best_offer", "contract_size", "ss_flag", "volume", "open_interest",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    required = valid_integer(frame["optionid"]) & (frame["secid"] == 108105)
    required = required & frame["cp_flag"].isin(["C", "P"])
    required = required & frame["am_settlement"].isin([0, 1]) & frame["exdate"].notna()
    required = required & np.isfinite(frame["strike_price"]) & (frame["strike_price"] > 0)
    frame = exclude_rows(frame, required, "invalid_required_fields", daily)
    if frame.duplicated(["secid", "date", "optionid"]).any():
        raise ValueError(f"Conflicting contract/date records in {month}; inspect the source.")

    standard = (frame["ss_flag"] == 0) & (frame["contract_size"] == 100)
    frame = exclude_rows(frame, standard, "nonstandard_contract", daily)
    valid_iv = np.isfinite(frame["impl_volatility"]) & (frame["impl_volatility"] > 0)
    frame = exclude_rows(frame, valid_iv, "invalid_iv", daily)
    valid_quotes = np.isfinite(frame["best_bid"]) & np.isfinite(frame["best_offer"])
    valid_quotes = valid_quotes & (frame["best_bid"] > 0)
    valid_quotes = valid_quotes & (frame["best_offer"] >= frame["best_bid"])
    frame = exclude_rows(frame, valid_quotes, "invalid_quotes", daily)

    frame["calendar_days_to_expiry"] = (frame["exdate"] - frame["date"]).dt.days
    # IvyDB's documented convention counts one fewer day for AM settlement.
    adjustment = frame["am_settlement"] * SETTINGS["am_maturity_adjustment_days"]
    frame["days_to_expiry"] = frame["calendar_days_to_expiry"] - adjustment
    frame = exclude_rows(frame, frame["days_to_expiry"] > 0, "invalid_maturity", daily)
    frame = frame.rename(columns={
        "exdate": "expiration", "cp_flag": "option_type",
        "impl_volatility": "implied_volatility", "best_bid": "bid", "best_offer": "ask",
    })
    # The exported option forward_price column is empty in the inspected data.
    # Replace it with the uniquely matched forward from the separate source.
    frame = frame.drop(columns=["forward_price"], errors="ignore")
    forward_table = prepare_forwards(forwards, month)
    keys = ["secid", "date", "expiration", "am_settlement"]
    frame = frame.merge(forward_table, on=keys, how="left", validate="many_to_one")
    frame = exclude_rows(frame, frame["forward_price"].notna(), "missing_forward", daily)

    frame["strike"] = frame["strike_price"] / SETTINGS["strike_divisor"]
    frame["maturity_years"] = frame["days_to_expiry"] / SETTINGS["days_per_year"]
    frame["log_moneyness"] = np.log(frame["strike"] / frame["forward_price"])
    frame["bid_ask_spread"] = frame["ask"] - frame["bid"]
    midpoint = (frame["ask"] + frame["bid"]) / 2
    frame["relative_bid_ask_spread"] = frame["bid_ask_spread"] / midpoint
    frame["fit_eligible"] = fitting_sample(frame)
    frame["split"] = assign_split(frame["date"])
    for column in ["volume", "open_interest"]:
        usable = np.isfinite(frame[column]) & (frame[column] >= 0)
        usable = usable & (frame[column] % 1 == 0)
        frame[column] = frame[column].where(usable)
    float_columns = [
        "strike", "forward_price", "implied_volatility", "bid", "ask", "volume",
        "open_interest", "maturity_years", "log_moneyness", "bid_ask_spread",
        "relative_bid_ask_spread",
    ]
    frame[float_columns] = frame[float_columns].astype("float64")
    for column in ["secid", "optionid"]:
        frame[column] = frame[column].astype("int64")
    for column in ["calendar_days_to_expiry", "days_to_expiry"]:
        frame[column] = frame[column].astype("int32")
    frame["am_settlement"] = frame["am_settlement"].astype("int8")
    frame = frame[OPTIONS_COLUMNS].sort_values(["date", "optionid"]).reset_index(drop=True)
    daily = complete_daily_summary(daily, frame, month)
    return frame, daily


def file_record(path, output_dir, rows):
    """Record the saved bytes so verification can detect changed output files."""
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": int(rows),
    }


def save_parquet(frame, path):
    """Finish each compressed table before giving it its final filename."""
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
    temporary.replace(path)


def check_output_directory(raw_dir, output_dir):
    """Protect original files and refuse to mix a new run with old data tables."""
    raw_dir = Path(raw_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if raw_dir == output_dir or raw_dir in output_dir.parents or output_dir in raw_dir.parents:
        raise ValueError("Raw and processed directories must be separate, non-overlapping folders.")
    option_dir = output_dir / "options"
    if not option_dir.resolve().is_relative_to(output_dir):
        raise ValueError("The options directory must stay inside the processed directory.")
    quality_dir = output_dir / "quality"
    if not quality_dir.resolve().is_relative_to(output_dir):
        raise ValueError("The quality directory must stay inside the processed directory.")
    if (output_dir / "underlying_daily.parquet").exists():
        raise ValueError("Prepared tables already exist. Choose a new --output-dir or move the old outputs.")
    if option_dir.exists() and any(option_dir.iterdir()):
        raise ValueError("Prepared option files already exist. Choose a new --output-dir or move the old outputs.")
    if output_dir.exists():
        unexpected = [path.name for path in output_dir.iterdir() if path.name not in {"quality", "options"}]
        if unexpected:
            raise ValueError("The output folder contains unrelated files. Choose a new --output-dir.")
    return raw_dir, output_dir


def prepare_data(raw_dir=Path("raw"), output_dir=Path("processed")):
    """Prepare the whole study after raw validation; do not overwrite prior tables."""
    raw_dir, output_dir = check_output_directory(raw_dir, output_dir)
    manifest = load_validated_manifest(output_dir)
    option_dir = output_dir / "options"
    underlying_path = output_dir / "underlying_daily.parquet"
    option_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "quality" / "preprocessing_summary.json"
    write_json(summary_path, {"status": "in_progress", "settings": SETTINGS})

    underlying = prepare_underlying(raw_dir, manifest)
    save_parquet(underlying, underlying_path)
    files = [file_record(underlying_path, output_dir, len(underlying))]
    monthly_reports = []
    for number, month in enumerate(OPTION_MONTHS, start=1):
        print(f"Preparing {month} ({number}/{len(OPTION_MONTHS)})", flush=True)
        options = read_source(raw_dir, manifest, "options", month)
        forwards = read_source(raw_dir, manifest, "forwards", month)
        cleaned, daily = prepare_options_month(options, forwards, underlying["date"], month)
        path = option_dir / f"{month}.parquet"
        save_parquet(cleaned, path)
        files.append(file_record(path, output_dir, len(cleaned)))
        monthly_reports.append(daily)

    daily_summary = pd.concat(monthly_reports, ignore_index=True)
    daily_path = output_dir / "quality" / "daily_summary.csv"
    daily_summary.to_csv(daily_path, index=False, date_format="%Y-%m-%d")
    files.append(file_record(daily_path, output_dir, len(daily_summary)))
    removed = {}
    for reason in REMOVAL_REASONS:
        removed[reason] = int(daily_summary["removed_" + reason].sum())
    summary = {
        "status": "prepared",
        "settings": SETTINGS,
        "source_manifest_sha256": sha256_file(output_dir / "quality" / "source_manifest.csv"),
        "expected_months": OPTION_MONTHS,
        "totals": {
            "raw_rows": int(daily_summary["raw_rows"].sum()),
            "retained_rows": int(daily_summary["retained_rows"].sum()),
            "fit_eligible_rows": int(daily_summary["fit_eligible_rows"].sum()),
            "removed": removed,
        },
        "files": files,
        "versions": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "pyarrow": pyarrow.__version__,
        },
    }
    write_json(summary_path, summary)
    print("Preparation finished. Run verify_processed.py before using the outputs.")
    return summary


def main():
    """Run preparation from the folder containing raw/, unless paths are supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed"))
    args = parser.parse_args()
    try:
        prepare_data(args.raw_dir, args.output_dir)
    except (ValueError, OSError, KeyError, pd.errors.ParserError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
