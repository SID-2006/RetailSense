
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "retail_transactions.csv"
)


def audit_data():
    total_rows = 0
    missing_values = {}
    negative_quantity_rows = 0
    cancelled_invoice_rows = 0
    non_positive_price_rows = 0

    earliest_date = None
    latest_date = None

    print("Starting data-quality audit...\n")

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        total_rows += len(chunk)

        # Count missing values
        null_counts = chunk.isnull().sum()

        for column, count in null_counts.items():
            missing_values[column] = (
                missing_values.get(column, 0) + count
            )

        # Identify potential returns
        negative_quantity_rows += (
            chunk["Quantity"] < 0
        ).sum()

        # Identify cancelled invoices
        cancelled_invoice_rows += (
            chunk["Invoice"]
            .astype(str)
            .str.startswith("C")
        ).sum()

        # Identify invalid or unusual prices
        non_positive_price_rows += (
            chunk["Price"] <= 0
        ).sum()

        # Track transaction date range
        dates = pd.to_datetime(
            chunk["InvoiceDate"],
            errors="coerce"
        )

        chunk_min = dates.min()
        chunk_max = dates.max()

        if pd.notna(chunk_min):
            earliest_date = (
                chunk_min if earliest_date is None
                else min(earliest_date, chunk_min)
            )

        if pd.notna(chunk_max):
            latest_date = (
                chunk_max if latest_date is None
                else max(latest_date, chunk_max)
            )

    print("DATA QUALITY REPORT")
    print("=" * 40)

    print("Total rows:", f"{total_rows:,}")

    print("\nMissing values:")
    for column, count in missing_values.items():
        print(f"{column}: {count:,}")

    print("\nPotential issues:")
    print("Negative quantity rows:", f"{negative_quantity_rows:,}")
    print("Cancelled invoice rows:", f"{cancelled_invoice_rows:,}")
    print("Zero or negative price rows:", f"{non_positive_price_rows:,}")

    print("\nDate range:")
    print("Earliest:", earliest_date)
    print("Latest:", latest_date)


if __name__ == "__main__":
    audit_data()
