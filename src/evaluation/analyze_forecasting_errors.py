import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    PROJECT_ROOT / "artifacts" / "model_metrics" / "forecast_predictions.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING ERROR ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(PREDICTIONS_FILE)

    df["error"] = df["predicted_quantity"] - df["actual_quantity"]
    df["absolute_error"] = df["error"].abs()

    summary = df.groupby("stockcode").agg(
        actual_mean=("actual_quantity", "mean"),
        predicted_mean=("predicted_quantity", "mean"),
        mean_error=("error", "mean"),
        mae=("absolute_error", "mean"),
        actual_max=("actual_quantity", "max"),
        predicted_max=("predicted_quantity", "max")
    ).reset_index()

    summary["bias"] = summary["mean_error"].apply(
        lambda x: "Overprediction" if x > 0 else "Underprediction"
    )

    print("\nForecasting error summary:")
    print(summary.round(2).to_string(index=False))

    print("\nError analysis completed.")


if __name__ == "__main__":
    main()