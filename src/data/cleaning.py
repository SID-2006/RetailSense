
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "retail_transactions.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)


def clean_sales_data():
    print("Starting sales data cleaning...\n")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Remove an older output file before generating a fresh one
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    total_rows = 0
    cancelled_rows = 0
    non_positive_quantity_rows = 0
    non_positive_price_rows = 0
    retained_rows = 0

    first_chunk = True

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        total_rows += len(chunk)

        # Standardize column names
        chunk.columns = [
            column.strip().lower().replace(" ", "_")
            for column in chunk.columns
        ]

        # 1. Identify cancelled invoices
        cancelled = (
            chunk["invoice"]
            .astype(str)
            .str.startswith("C")
        )

        cancelled_rows += cancelled.sum()

        remaining = chunk.loc[~cancelled].copy()

        # 2. Remove zero or negative quantities
        invalid_quantity = remaining["quantity"] <= 0

        non_positive_quantity_rows += invalid_quantity.sum()

        remaining = remaining.loc[~invalid_quantity].copy()

        # 3. Remove zero or negative prices
        invalid_price = remaining["price"] <= 0

        non_positive_price_rows += invalid_price.sum()

        remaining = remaining.loc[~invalid_price].copy()

        # Calculate transaction revenue
        remaining["revenue"] = (
            remaining["quantity"] * remaining["price"]
        )

        retained_rows += len(remaining)

        # Save cleaned transactions incrementally
        remaining.to_csv(
            OUTPUT_FILE,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

        print(f"Processed {total_rows:,} rows...")

    print("\nSALES CLEANING REPORT")
    print("=" * 45)

    print("Original rows:", f"{total_rows:,}")
    print("Cancelled invoices excluded:", f"{cancelled_rows:,}")
    print(
        "Non-positive quantities excluded:",
        f"{non_positive_quantity_rows:,}"
    )
    print(
        "Non-positive prices excluded:",
        f"{non_positive_price_rows:,}"
    )
    print("Retained sales rows:", f"{retained_rows:,}")

    print("\nSaved cleaned dataset:")
    print(OUTPUT_FILE)

    print("\nCleaning completed successfully.")


if __name__ == "__main__":
    clean_sales_data()
