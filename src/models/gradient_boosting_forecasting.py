import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "features" / "forecast_train.csv"
TEST_FILE = PROJECT_ROOT / "data" / "features" / "forecast_test.csv"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "model_metrics"

FEATURES = [
    "stockcode",
    "weekday",
    "month",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7"
]

TARGET = "quantity_sold"


def main():

    print("=" * 60)
    print("RETAILSENSE - HIST GRADIENT BOOSTING FORECASTING")
    print("=" * 60)

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    # Preserve original product identifiers
    test_product_codes = test["stockcode"].copy()

    # Consistent product encoding
    categories = sorted(train["stockcode"].unique())
    product_mapping = {
        product: index
        for index, product in enumerate(categories)
    }

    train["stockcode"] = train["stockcode"].map(product_mapping)
    test["stockcode"] = test["stockcode"].map(product_mapping)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )

    print("\nTraining Gradient Boosting model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nModel evaluation:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        MODEL_DIR / "gradient_boosting_demand.pkl"
    )

    prediction_results = pd.DataFrame({
        "sales_date": test["sales_date"],
        "stockcode": test_product_codes,
        "actual_quantity": y_test,
        "predicted_quantity": predictions
    })

    prediction_results.to_csv(
        METRICS_DIR / "gradient_boosting_predictions.csv",
        index=False
    )

    print("\nGradient Boosting model saved successfully.")
    print("\nPredictions saved successfully.")


if __name__ == "__main__":
    main()