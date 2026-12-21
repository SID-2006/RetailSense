
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "data_quality"


def analyze_missing_values():
    print("Analyzing missing values...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    missing_counts = None

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        total_rows += len(chunk)

        current_missing = chunk.isnull().sum()

        if missing_counts is None:
            missing_counts = current_missing
        else:
            missing_counts += current_missing

        print(f"Processed {total_rows:,} rows...")

    report = pd.DataFrame({
        "column": missing_counts.index,
        "missing_count": missing_counts.values
    })

    report["missing_percentage"] = (
        report["missing_count"] / total_rows * 100
    ).round(2)

    report["non_missing_count"] = (
        total_rows - report["missing_count"]
    )

    report = report.sort_values(
        "missing_count",
        ascending=False
    )

    output_file = OUTPUT_DIR / "missing_values_summary.csv"

    report.to_csv(output_file, index=False)

    print("\nMISSING VALUE REPORT")
    print("=" * 55)
    print("Total rows:", f"{total_rows:,}")
    print(report.to_string(index=False))

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    analyze_missing_values()
