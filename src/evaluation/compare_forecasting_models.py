import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = PROJECT_ROOT / "data" / "features" / "forecast_test.csv"

PREDICTIONS_FILE = (
    PROJECT_ROOT / "artifacts" / "model_metrics" / "forecast_predictions.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - THREE MODEL COMPARISON")
    print("=" * 60)

    test = pd.read_csv(TEST_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    results = []

    for product in test["stockcode"].unique():

        actual = test.loc[
            test["stockcode"] == product, "quantity_sold"
        ].reset_index(drop=True)

        product_test = test[test["stockcode"] == product]

        product_predictions = predictions[
            predictions["stockcode"] == product
        ]

        lag1 = product_test["lag_1"].reset_index(drop=True)
        lag7 = product_test["lag_7"].reset_index(drop=True)

        rf = product_predictions[
            "predicted_quantity"
        ].reset_index(drop=True)

        results.append({
            "stockcode": product,
            "lag1_mae": mean_absolute_error(actual, lag1),
            "lag7_mae": mean_absolute_error(actual, lag7),
            "rf_mae": mean_absolute_error(actual, rf),
            "lag1_rmse": mean_squared_error(actual, lag1) ** 0.5,
            "lag7_rmse": mean_squared_error(actual, lag7) ** 0.5,
            "rf_rmse": mean_squared_error(actual, rf) ** 0.5
        })

    results_df = pd.DataFrame(results)

    print("\nProduct-wise model comparison:")
    print(results_df.round(2).to_string(index=False))

    print("\nComparison completed.")


if __name__ == "__main__":
    main()