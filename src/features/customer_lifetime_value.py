
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "features" / "customer_clv.csv"
)


def load_transactions():
    columns = [
        "invoice",
        "customer_id",
        "invoicedate",
        "revenue"
    ]

    transactions = pd.read_csv(
        INPUT_FILE,
        usecols=columns,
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

    return transactions


def calculate_customer_clv(transactions):
    customer_clv = transactions.groupby("customer_id").agg(
        total_revenue=("revenue", "sum"),
        total_orders=("invoice", "nunique"),
        first_purchase=("invoicedate", "min"),
        last_purchase=("invoicedate", "max")
    ).reset_index()

    customer_clv["customer_lifespan_days"] = (
        customer_clv["last_purchase"]
        - customer_clv["first_purchase"]
    ).dt.days

    customer_clv["average_order_value"] = (
        customer_clv["total_revenue"]
        / customer_clv["total_orders"]
    )

    customer_clv = customer_clv.sort_values(
        "total_revenue",
        ascending=False
    )

    return customer_clv


def main():
    print("=" * 60)
    print("RETAILSENSE - HISTORICAL CUSTOMER LIFETIME VALUE")
    print("=" * 60)

    transactions = load_transactions()
    transactions = prepare_transactions(transactions)

    customer_clv = calculate_customer_clv(transactions)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    customer_clv.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nCLV calculation completed.")
    print(f"Customers analyzed: {len(customer_clv):,}")
    print(f"Total historical revenue: £{customer_clv['total_revenue'].sum():,.2f}")

    print("\nTop 10 customers by historical revenue:")
    print(customer_clv.head(10).to_string(index=False))

    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
