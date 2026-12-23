import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_product_sales.csv"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - WEEKDAY SALES ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df["weekday"] = df["sales_date"].dt.day_name()

    daily_totals = (
        df.groupby(["sales_date", "weekday"], as_index=False)
        .agg(
            quantity_sold=("quantity_sold", "sum"),
            revenue=("revenue", "sum")
        )
    )

    weekday_summary = (
        daily_totals.groupby("weekday")
        .agg(
            active_days=("sales_date", "nunique"),
            total_quantity=("quantity_sold", "sum"),
            average_daily_quantity=("quantity_sold", "mean"),
            total_revenue=("revenue", "sum")
        )
    )

    weekday_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    weekday_summary = weekday_summary.reindex(weekday_order)

    print("\nSales summary by weekday:")
    print(weekday_summary.round(2).to_string())

    print("\nTotal active sales days:", len(daily_totals))

    print("\nWeekday analysis completed.")


if __name__ == "__main__":
    main()