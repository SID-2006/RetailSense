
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

NUMERIC_COLUMNS = [
    "quantity",
    "price",
    "revenue"
]


def analyze_outliers():
    print("Analyzing numerical outliers...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = {
        column: []
        for column in NUMERIC_COLUMNS
    }

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        for column in NUMERIC_COLUMNS:
            data[column].extend(
                chunk[column].dropna().tolist()
            )

        print(
            f"Processed {sum(len(values) for values in data.values()) // 3:,} rows..."
        )

    results = []

    for column, values in data.items():
        series = pd.Series(values)

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            (series < lower_bound)
            | (series > upper_bound)
        )

        results.append({
            "column": column,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "minimum": series.min(),
            "maximum": series.max(),
            "outlier_count": int(outlier_mask.sum()),
            "outlier_percentage": round(
                outlier_mask.mean() * 100, 2
            )
        })

    report = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "outlier_summary.csv"
    report.to_csv(output_file, index=False)

    print("\nOUTLIER ANALYSIS REPORT")
    print("=" * 65)
    print(report.to_string(index=False))

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    analyze_outliers()
