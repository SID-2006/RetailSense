
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"

# Financial and service-related stock codes.
EXCLUDED_CODES = {
    "M",
    "DOT",
    "POST",
    "AMAZONFEE",
    "B",
    "ADJUST"
}


def create_merchandise_dataset():
    print("Creating merchandise sales dataset...\n")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    excluded_rows = 0
    retained_rows = 0

    with pd.read_csv(
        INPUT_FILE,
        chunksize=100_000,
        low_memory=False
    ) as reader:

        for chunk in reader:
            total_rows += len(chunk)

            # Exclude identified non-merchandise entries.
            mask = ~chunk["stockcode"].astype(str).isin(EXCLUDED_CODES)

            merchandise = chunk[mask]

            excluded_rows += len(chunk) - len(merchandise)
            retained_rows += len(merchandise)

            merchandise.to_csv(
                OUTPUT_FILE,
                mode="w" if retained_rows == len(merchandise) else "a",
                header=retained_rows == len(merchandise),
                index=False
            )

            print(f"Processed {total_rows:,} rows...")

    print("\nMERCHANDISE DATASET SUMMARY")
    print("=" * 60)
    print("Original cleaned rows:", f"{total_rows:,}")
    print("Excluded rows:", f"{excluded_rows:,}")
    print("Retained rows:", f"{retained_rows:,}")
    print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    create_merchandise_dataset()
