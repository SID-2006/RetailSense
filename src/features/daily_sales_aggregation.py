import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "merchandise_sales.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_product_sales.csv"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - DAILY SALES AGGREGATION")
    print("=" * 60)

    df = pd.read_csv(
        INPUT_FILE,
        usecols=["invoicedate", "stockcode", "quantity", "revenue"]
    )

    df["invoicedate"] = pd.to_datetime(
        df["invoicedate"],
        format="%d-%m-%Y %H:%M"
    )

    df["sales_date"] = df["invoicedate"].dt.normalize()

    daily_sales = (
        df.groupby(
            ["sales_date", "stockcode"],
            as_index=False
        )
        .agg(
            quantity_sold=("quantity", "sum"),
            revenue=("revenue", "sum"),
            transaction_lines=("quantity", "count")
        )
    )

    daily_sales.to_csv(OUTPUT_FILE, index=False)

    print(f"Original transaction lines: {len(df):,}")
    print(f"Daily product records: {len(daily_sales):,}")
    print(f"Unique products: {daily_sales['stockcode'].nunique():,}")
    print(f"Unique sales dates: {daily_sales['sales_date'].nunique():,}")

    print("\nDate range:")
    print(daily_sales["sales_date"].min(), "to", daily_sales["sales_date"].max())

    print("\nSample daily sales:")
    print(daily_sales.head(10).to_string(index=False))

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()