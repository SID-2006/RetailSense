import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    PROJECT_ROOT / "artifacts" / "model_metrics" / "forecast_predictions.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - MONTHLY FORECASTING ERROR ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(PREDICTIONS_FILE)

    df["sales_date"] = pd.to_datetime(df["sales_date"])

    df["error"] = (
        df["predicted_quantity"] - df["actual_quantity"]
    )

    df["absolute_error"] = df["error"].abs()

    df["month_period"] = df["sales_date"].dt.to_period("M")

    monthly = df.groupby("month_period").agg(
        actual_demand=("actual_quantity", "sum"),
        predicted_demand=("predicted_quantity", "sum"),
        mean_error=("error", "mean"),
        mae=("absolute_error", "mean"),
        observations=("actual_quantity", "count")
    ).reset_index()

    monthly["bias"] = monthly["mean_error"].apply(
        lambda x: "Overprediction" if x > 0 else "Underprediction"
    )

    print("\nMonthly forecasting performance:")
    print(monthly.round(2).to_string(index=False))

    print("\nMonthly evaluation completed.")


if __name__ == "__main__":
    main()