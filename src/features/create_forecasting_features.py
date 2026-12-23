import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_dataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_features.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - TIME SERIES FEATURE ENGINEERING")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df = df.sort_values(
        ["stockcode", "sales_date"]
    ).reset_index(drop=True)

    grouped = df.groupby("stockcode")["quantity_sold"]

    # Historical demand features
    df["lag_1"] = grouped.shift(1)
    df["lag_7"] = grouped.shift(7)
    df["lag_14"] = grouped.shift(14)

    # Rolling statistics using only previous observations
    df["rolling_mean_7"] = (
        df.groupby("stockcode")["quantity_sold"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    df["rolling_mean_14"] = (
        df.groupby("stockcode")["quantity_sold"]
        .transform(lambda x: x.shift(1).rolling(14).mean())
    )

    df["rolling_std_7"] = (
        df.groupby("stockcode")["quantity_sold"]
        .transform(lambda x: x.shift(1).rolling(7).std())
    )

    # Calendar features
    df["weekday"] = df["sales_date"].dt.day_of_week
    df["month"] = df["sales_date"].dt.month

    # Remove rows without sufficient historical observations
    df = df.dropna().reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature engineering summary:")
    print("Rows after feature engineering:", len(df))
    print("Products:", df["stockcode"].nunique())
    print("Features:", df.columns.tolist())

    print("\nSample records:")
    print(df.head(5).to_string(index=False))

    print(f"\nDataset saved to: {OUTPUT_FILE}")
    print("\nTime-series feature engineering completed.")


if __name__ == "__main__":
    main()