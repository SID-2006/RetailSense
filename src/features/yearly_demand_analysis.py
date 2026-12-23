import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_total_demand.csv"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - YEAR-OVER-YEAR DEMAND ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df["year_month"] = df["sales_date"].dt.to_period("M")

    monthly = (
        df.groupby("year_month")
        .agg(
            active_days=("sales_date", "nunique"),
            total_quantity=("total_quantity", "sum"),
            average_daily_demand=("total_quantity", "mean"),
            total_revenue=("total_revenue", "sum")
        )
        .reset_index()
    )

    monthly["year"] = monthly["year_month"].dt.year
    monthly["month"] = monthly["year_month"].dt.month

    print("\nMonthly demand by year:")
    print(monthly.round(2).to_string(index=False))

    print("\nYearly summary:")

    yearly = (
        monthly.groupby("year")
        .agg(
            active_days=("active_days", "sum"),
            total_quantity=("total_quantity", "sum"),
            average_monthly_quantity=("total_quantity", "mean"),
            total_revenue=("total_revenue", "sum")
        )
    )

    print(yearly.round(2).to_string())

    print("\nYear-over-year analysis completed.")


if __name__ == "__main__":
    main()