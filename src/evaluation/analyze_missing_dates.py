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
    print("RETAILSENSE - MISSING DATE ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    actual_dates = pd.DatetimeIndex(
        df["sales_date"].unique()
    ).sort_values()

    complete_dates = pd.date_range(
        start=actual_dates.min(),
        end=actual_dates.max(),
        freq="D"
    )

    missing_dates = complete_dates.difference(actual_dates)

    print(f"First date: {complete_dates.min().date()}")
    print(f"Last date: {complete_dates.max().date()}")
    print(f"Total calendar days: {len(complete_dates)}")
    print(f"Dates with sales: {len(actual_dates)}")
    print(f"Dates without sales: {len(missing_dates)}")

    print("\nFirst 20 dates without sales:")

    for date in missing_dates[:20]:
        print(date.date())

    print("\nMissing dates by weekday:")

    if len(missing_dates) > 0:
        missing_weekdays = pd.Series(
            missing_dates.day_name()
        ).value_counts()

        print(missing_weekdays.to_string())

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()