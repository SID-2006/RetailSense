
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)


def validate_sales_data():
    print("Validating cleaned sales dataset...\n")

    total_rows = 0
    cancelled_rows = 0
    invalid_quantity_rows = 0
    invalid_price_rows = 0
    missing_customer_ids = 0
    missing_descriptions = 0
    total_revenue = 0.0

    earliest_date = None
    latest_date = None

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        total_rows += len(chunk)

        cancelled = (
            chunk["invoice"]
            .astype(str)
            .str.startswith("C")
        )

        cancelled_rows += cancelled.sum()

        invalid_quantity_rows += (
            chunk["quantity"] <= 0
        ).sum()

        invalid_price_rows += (
            chunk["price"] <= 0
        ).sum()

        missing_customer_ids += (
            chunk["customer_id"].isna()
        ).sum()

        missing_descriptions += (
            chunk["description"].isna()
        ).sum()

        # Verify revenue calculation
        expected_revenue = (
            chunk["quantity"] * chunk["price"]
        )

        revenue_matches = (
            expected_revenue - chunk["revenue"]
        ).abs() < 0.000001

        if not revenue_matches.all():
            raise ValueError("Revenue calculation mismatch found!")

        total_revenue += chunk["revenue"].sum()

        # Track date range
        dates = pd.to_datetime(
            chunk["invoicedate"],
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

    print("=" * 45)
    print("CLEANED DATA VALIDATION REPORT")
    print("=" * 45)

    print("Total rows:", f"{total_rows:,}")
    print("Cancelled invoices remaining:", cancelled_rows)
    print("Invalid quantities remaining:", invalid_quantity_rows)
    print("Invalid prices remaining:", invalid_price_rows)

    print("\nMissing values:")
    print("Customer IDs:", f"{missing_customer_ids:,}")
    print("Descriptions:", f"{missing_descriptions:,}")

    print("\nBusiness metrics:")
    print("Total revenue:", f"{total_revenue:,.2f}")
    print("Earliest transaction:", earliest_date)
    print("Latest transaction:", latest_date)

    print("\nValidation status:")

    if (
        cancelled_rows == 0
        and invalid_quantity_rows == 0
        and invalid_price_rows == 0
    ):
        print("PASS: All cleaning rules verified.")
    else:
        print("FAIL: Unexpected records remain.")


if __name__ == "__main__":
    validate_sales_data()
