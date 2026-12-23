import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecast_test.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - NAIVE FORECASTING BASELINE")
    print("=" * 60)

    test = pd.read_csv(TEST_FILE)

    actual = test["quantity_sold"]
    predictions = test["lag_1"]

    mae = mean_absolute_error(actual, predictions)

    rmse = mean_squared_error(
        actual,
        predictions
    ) ** 0.5

    r2 = r2_score(actual, predictions)

    print("\nNaive baseline evaluation:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    print("\nBaseline evaluation completed.")


if __name__ == "__main__":
    main()