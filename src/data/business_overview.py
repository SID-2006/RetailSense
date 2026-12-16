
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)


def analyze_business_overview():
    print("Analyzing business overview...\n")

    total_rows = 0
    unique_invoices = set()
    unique_products = set()
    unique_customers = set()
    unique_countries = set()

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        total_rows += len(chunk)

        unique_invoices.update(
            chunk["invoice"].astype(str).unique()
        )

        unique_products.update(
            chunk["stockcode"].astype(str).unique()
        )

        unique_customers.update(
            chunk["customer_id"].dropna().unique()
        )

        unique_countries.update(
            chunk["country"].dropna().unique()
        )

        print(f"Processed {total_rows:,} rows...")

    invoice_count = len(unique_invoices)
    product_count = len(unique_products)
    customer_count = len(unique_customers)
    country_count = len(unique_countries)

    average_lines_per_invoice = (
        total_rows / invoice_count
        if invoice_count else 0
    )

    print("\nBUSINESS OVERVIEW")
    print("=" * 45)

    print("Total transaction rows:", f"{total_rows:,}")
    print("Unique invoices:", f"{invoice_count:,}")
    print("Unique products:", f"{product_count:,}")
    print("Unique customers:", f"{customer_count:,}")
    print("Countries served:", f"{country_count:,}")

    print(
        "Average transaction lines per invoice:",
        f"{average_lines_per_invoice:.2f}"
    )


if __name__ == "__main__":
    analyze_business_overview()
