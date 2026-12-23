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
    print("RETAILSENSE - MONTHLY DEMAND ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df["month"] = df["sales_date"].dt.month
    df["month_name"] = df["sales_date"].dt.month_name()

    monthly = (
        df.groupby(["month", "month_name"])
        .agg(
            active_days=("sales_date", "nunique"),
            total_quantity=("total_quantity", "sum"),
            average_daily_demand=("total_quantity", "mean"),
            total_revenue=("total_revenue", "sum")
        )
        .reset_index()
    )

    print("\nMonthly demand summary:")
    print(monthly.round(2).to_string(index=False))

    print("\nHighest-demand month:")
    print(
        monthly.loc[
            monthly["total_quantity"].idxmax()
        ].to_string()
    )

    print("\nLowest-demand month:")
    print(
        monthly.loc[
            monthly["total_quantity"].idxmin()
        ].to_string()
    )


if __name__ == "__main__":
    main()