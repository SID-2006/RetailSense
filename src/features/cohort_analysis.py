
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "features"

COHORT_OUTPUT = OUTPUT_DIR / "customer_cohorts.csv"
RETENTION_OUTPUT = OUTPUT_DIR / "cohort_retention.csv"


def load_transactions():
    transactions = pd.read_csv(
        INPUT_FILE,
        usecols=["customer_id", "invoicedate", "invoice"],
        dtype={"customer_id": "Int64"}
    )

    print(f"Transactions loaded: {len(transactions):,}")

    return transactions


def prepare_transactions(transactions):
    transactions = transactions.dropna(
        subset=["customer_id"]
    ).copy()

    transactions["invoicedate"] = pd.to_datetime(
        transactions["invoicedate"],
        format="%d-%m-%Y %H:%M"
    )

    transactions["invoice_month"] = (
        transactions["invoicedate"]
        .dt.to_period("M")
    )

    return transactions


def assign_cohorts(transactions):
    transactions["cohort_month"] = (
        transactions.groupby("customer_id")["invoice_month"]
        .transform("min")
    )

    transactions["cohort_index"] = (
        (transactions["invoice_month"].dt.year
         - transactions["cohort_month"].dt.year) * 12
        +
        (transactions["invoice_month"].dt.month
         - transactions["cohort_month"].dt.month)
        + 1
    )

    return transactions


def calculate_retention(transactions):
    cohort_data = transactions.groupby(
        ["cohort_month", "cohort_index"]
    )["customer_id"].nunique().reset_index()

    cohort_counts = cohort_data.pivot(
        index="cohort_month",
        columns="cohort_index",
        values="customer_id"
    )

    cohort_sizes = cohort_counts.iloc[:, 0]

    retention = cohort_counts.divide(
        cohort_sizes,
        axis=0
    ) * 100

    return cohort_counts, retention


def main():
    print("=" * 60)
    print("RETAILSENSE - CUSTOMER COHORT ANALYSIS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transactions = load_transactions()
    transactions = prepare_transactions(transactions)
    transactions = assign_cohorts(transactions)

    cohort_counts, retention = calculate_retention(transactions)

    transactions.to_csv(COHORT_OUTPUT, index=False)
    retention.to_csv(RETENTION_OUTPUT)

    print("\nCohort sizes:")
    print(cohort_counts.iloc[:, 0].to_string())

    print("\nCustomer retention (%):")
    print(retention.round(2).to_string())

    print(f"\nCohort data saved: {COHORT_OUTPUT}")
    print(f"Retention data saved: {RETENTION_OUTPUT}")


if __name__ == "__main__":
    main()
