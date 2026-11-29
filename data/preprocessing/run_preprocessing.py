"""Run raw validation, preparation, and output verification in that order."""

import argparse
from pathlib import Path

from prepare_data import check_output_directory, prepare_data
from validate_raw import validate_raw
from verify_processed import verify_processed


def run_preprocessing(raw_dir=Path("raw"), output_dir=Path("processed")):
    """Coordinate the three stages; an error stops all subsequent stages."""
    raw_dir, output_dir = check_output_directory(raw_dir, output_dir)
    print("Stage 1 of 3: validating the original monthly files.", flush=True)
    validate_raw(raw_dir, output_dir)

    print("Stage 2 of 3: preparing the complete study dataset.", flush=True)
    prepare_data(raw_dir, output_dir)

    print("Stage 3 of 3: verifying the saved processed tables.", flush=True)
    summary = verify_processed(output_dir)
    totals = summary["totals"]
    print("Preprocessing and verification completed successfully.", flush=True)
    print(f"Cleaned option observations: {totals['retained_rows']:,}")
    print(f"Observations in the proposed fitting sample: {totals['fit_eligible_rows']:,}")
    if summary["verification"]["zero_fit_date_count"]:
        print("Some dates have no fitting-eligible observations. Review the quality report before modeling.")
    print(f"Outputs: {Path(output_dir).resolve()}")
    return summary


def main():
    """Use raw/ and processed/ in the working folder unless paths are provided."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed"))
    args = parser.parse_args()
    try:
        run_preprocessing(args.raw_dir, args.output_dir)
    except Exception as error:
        # Each stage records its own status. Never print success after a failure.
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
