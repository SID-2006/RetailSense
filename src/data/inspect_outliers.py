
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

COLUMNS = ["quantity", "price", "revenue"]
TOP_N = 20


def inspect_outliers():
    print("Inspecting extreme transactions...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    top_records = {
        column: pd.DataFrame()
        for column in COLUMNS
    }

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        for column in COLUMNS:
            combined = pd.concat(
                [top_records[column], chunk],
                ignore_index=True
            )

            top_records[column] = (
                combined
                .nlargest(TOP_N, column)
                .copy()
            )

    for column in COLUMNS:
        result = top_records[column]

        output_file = (
            OUTPUT_DIR / f"top_{column}_transactions.csv"
        )

        result.to_csv(output_file, index=False)

        print(f"\nTOP {TOP_N} BY {column.upper()}")
        print("=" * 65)

        print(
            result[
                [
                    "invoice",
                    "stockcode",
                    "description",
                    "quantity",
                    "price",
                    "revenue"
                ]
            ].to_string(index=False)
        )

        print("\nSaved:", output_file)

    print("\nInspection completed.")


if __name__ == "__main__":
    inspect_outliers()
