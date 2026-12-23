import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = PROJECT_ROOT / "data" / "features" / "forecast_test.csv"
PREDICTIONS_FILE = PROJECT_ROOT / "artifacts" / "model_metrics" / "forecast_predictions.csv"


def main():
    print("=" * 60)
    print("RETAILSENSE - PRODUCT-WISE FORECASTING EVALUATION")
    print("=" * 60)

    test = pd.read_csv(TEST_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    results = []

    for product in test["stockcode"].unique():
        actual = test.loc[
            test["stockcode"] == product, "quantity_sold"
        ].reset_index(drop=True)

        baseline = test.loc[
            test["stockcode"] == product, "lag_1"
        ].reset_index(drop=True)

        predicted = predictions.loc[
            predictions["stockcode"] == product, "predicted_quantity"
        ].reset_index(drop=True)

        results.append({
            "stockcode": product,
            "baseline_mae": mean_absolute_error(actual, baseline),
            "model_mae": mean_absolute_error(actual, predicted),
            "baseline_rmse": mean_squared_error(actual, baseline) ** 0.5,
            "model_rmse": mean_squared_error(actual, predicted) ** 0.5,
            "baseline_r2": r2_score(actual, baseline),
            "model_r2": r2_score(actual, predicted)
        })

    results_df = pd.DataFrame(results)

    print("\nProduct-wise evaluation:")
    print(results_df.round(4).to_string(index=False))

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()