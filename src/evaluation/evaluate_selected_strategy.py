import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "features" / "forecast_train.csv"
TEST_FILE = PROJECT_ROOT / "data" / "features" / "forecast_test.csv"

PREDICTIONS_FILE = (
    PROJECT_ROOT / "artifacts" / "model_metrics" / "forecast_predictions.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - SELECTED STRATEGY EVALUATION")
    print("=" * 60)

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    rf_predictions = pd.read_csv(PREDICTIONS_FILE)

    # Select the best baseline using training data only
    selected_strategies = {}

    for product in train["stockcode"].unique():

        product_data = train[train["stockcode"] == product]

        lag1_mae = mean_absolute_error(
            product_data["quantity_sold"],
            product_data["lag_1"]
        )

        lag7_mae = mean_absolute_error(
            product_data["quantity_sold"],
            product_data["lag_7"]
        )

        selected_strategies[product] = (
            "lag_1" if lag1_mae <= lag7_mae else "lag_7"
        )

    results = []

    for product, strategy in selected_strategies.items():

        product_test = test[test["stockcode"] == product]

        actual = product_test["quantity_sold"].reset_index(drop=True)
        baseline = product_test[strategy].reset_index(drop=True)

        product_rf = rf_predictions[
            rf_predictions["stockcode"] == product
        ]

        rf = product_rf["predicted_quantity"].reset_index(drop=True)

        results.append({
            "stockcode": product,
            "selected_strategy": strategy,
            "baseline_mae": mean_absolute_error(actual, baseline),
            "rf_mae": mean_absolute_error(actual, rf),
            "baseline_rmse": mean_squared_error(actual, baseline) ** 0.5,
            "rf_rmse": mean_squared_error(actual, rf) ** 0.5
        })

    results_df = pd.DataFrame(results)

    print("\nTest-set comparison:")
    print(results_df.round(2).to_string(index=False))

    print("\nOverall comparison:")
    print(
        f"Selected baseline MAE: "
        f"{results_df['baseline_mae'].mean():.2f}"
    )
    print(
        f"Random Forest MAE:     "
        f"{results_df['rf_mae'].mean():.2f}"
    )
    print(
        f"Selected baseline RMSE: "
        f"{(results_df['baseline_rmse'] ** 2).mean() ** 0.5:.2f}"
    )
    print(
        f"Random Forest RMSE:     "
        f"{(results_df['rf_rmse'] ** 2).mean() ** 0.5:.2f}"
    )

    print("\nSelected strategy evaluation completed.")


if __name__ == "__main__":
    main()