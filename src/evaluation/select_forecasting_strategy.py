import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "features" / "forecast_train.csv"


def main():

    print("=" * 60)
    print("RETAILSENSE - PRODUCT-WISE STRATEGY SELECTION")
    print("=" * 60)

    train = pd.read_csv(TRAIN_FILE)

    results = []

    for product in train["stockcode"].unique():

        product_data = train[
            train["stockcode"] == product
        ]

        actual = product_data["quantity_sold"]

        strategies = {
            "Lag-1": product_data["lag_1"],
            "Lag-7": product_data["lag_7"]
        }

        for strategy, predictions in strategies.items():

            mae = mean_absolute_error(actual, predictions)

            results.append({
                "stockcode": product,
                "strategy": strategy,
                "mae": mae
            })

    results_df = pd.DataFrame(results)

    best_strategies = (
        results_df.loc[
            results_df.groupby("stockcode")["mae"].idxmin()
        ]
        .sort_values("stockcode")
    )

    print("\nBest baseline strategy per product (training data):")
    print(best_strategies.round(2).to_string(index=False))

    print("\nStrategy selection completed.")


if __name__ == "__main__":
    main()