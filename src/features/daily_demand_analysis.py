import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_product_sales.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_total_demand.csv"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - DAILY TOTAL DEMAND ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    daily_demand = (
        df.groupby("sales_date", as_index=False)
        .agg(
            total_quantity=("quantity_sold", "sum"),
            total_revenue=("revenue", "sum"),
            unique_products=("stockcode", "nunique"),
            transaction_lines=("transaction_lines", "sum")
        )
    )

    daily_demand["weekday"] = daily_demand["sales_date"].dt.day_name()
    daily_demand["month"] = daily_demand["sales_date"].dt.month
    daily_demand["year"] = daily_demand["sales_date"].dt.year

    daily_demand.to_csv(OUTPUT_FILE, index=False)

    print(f"Total sales days: {len(daily_demand):,}")
    print(f"Total quantity sold: {daily_demand['total_quantity'].sum():,}")
    print(f"Total revenue: £{daily_demand['total_revenue'].sum():,.2f}")

    print("\nDaily demand statistics:")
    print(daily_demand["total_quantity"].describe().round(2))

    print("\nTop 10 highest-demand days:")

    print(
        daily_demand.nlargest(10, "total_quantity")[
            ["sales_date", "weekday", "total_quantity", "total_revenue"]
        ].to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()