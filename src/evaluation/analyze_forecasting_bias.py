import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    PROJECT_ROOT / "artifacts" / "model_metrics" / "forecast_predictions.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING BIAS ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(PREDICTIONS_FILE)

    summary = df.groupby("stockcode").agg(
        actual_total=("actual_quantity", "sum"),
        predicted_total=("predicted_quantity", "sum"),
        actual_average=("actual_quantity", "mean"),
        predicted_average=("predicted_quantity", "mean")
    ).reset_index()

    summary["total_bias"] = (
        summary["predicted_total"] - summary["actual_total"]
    )

    summary["bias_percentage"] = (
        summary["total_bias"] / summary["actual_total"]
    ) * 100

    print("\nProduct-wise forecasting bias:")
    print(summary.round(2).to_string(index=False))

    print("\nBias analysis completed.")


if __name__ == "__main__":
    main()