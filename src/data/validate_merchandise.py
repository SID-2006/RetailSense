
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MASTER_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
MERCHANDISE_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"

EXCLUDED_CODES = {
    "M",
    "DOT",
    "POST",
    "AMAZONFEE",
    "B",
    "ADJUST"
}


def validate_merchandise():
    print("Validating merchandise dataset...\n")

    master_rows = 0
    excluded_rows = 0
    excluded_revenue = 0
    master_revenue = 0
    master_quantity = 0

    merchandise_rows = 0
    merchandise_revenue = 0
    merchandise_quantity = 0
    invalid_rows = 0

    # Audit the original cleaned dataset.
    for chunk in pd.read_csv(
        MASTER_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        mask = chunk["stockcode"].astype(str).isin(EXCLUDED_CODES)

        master_rows += len(chunk)
        excluded_rows += mask.sum()

        master_revenue += chunk["revenue"].sum()
        master_quantity += chunk["quantity"].sum()

        excluded_revenue += chunk.loc[mask, "revenue"].sum()

    # Audit the merchandise dataset.
    for chunk in pd.read_csv(
        MERCHANDISE_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        invalid_mask = chunk["stockcode"].astype(str).isin(EXCLUDED_CODES)

        merchandise_rows += len(chunk)
        invalid_rows += invalid_mask.sum()

        merchandise_revenue += chunk["revenue"].sum()
        merchandise_quantity += chunk["quantity"].sum()

    expected_rows = master_rows - excluded_rows

    revenue_difference = (
        master_revenue - merchandise_revenue - excluded_revenue
    )

    print("=" * 65)
    print("MERCHANDISE VALIDATION REPORT")
    print("=" * 65)

    print("Master rows:", f"{master_rows:,}")
    print("Excluded rows:", f"{excluded_rows:,}")
    print("Merchandise rows:", f"{merchandise_rows:,}")
    print("Expected merchandise rows:", f"{expected_rows:,}")
    print("Invalid stock-code rows:", f"{invalid_rows:,}")

    print("\nREVENUE")
    print("Master revenue:", round(master_revenue, 2))
    print("Merchandise revenue:", round(merchandise_revenue, 2))
    print("Excluded revenue:", round(excluded_revenue, 2))
    print("Reconciliation difference:", round(revenue_difference, 2))

    print("\nQUANTITY")
    print("Master quantity:", master_quantity)
    print("Merchandise quantity:", merchandise_quantity)

    passed = (
        merchandise_rows == expected_rows
        and invalid_rows == 0
        and abs(revenue_difference) < 0.01
        and master_quantity
        == merchandise_quantity
        + sum_quantity_excluded(master_quantity, merchandise_quantity)
    )

    print("\nVALIDATION STATUS:", "PASS" if passed else "FAIL")


def sum_quantity_excluded(master_quantity, merchandise_quantity):
    return master_quantity - merchandise_quantity


if __name__ == "__main__":
    validate_merchandise()
