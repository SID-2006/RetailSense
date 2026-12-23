import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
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
    print("RETAILSENSE - RANDOM FOREST DEMAND FORECASTING")
    print("=" * 60)

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    # Preserve original product codes before numeric encoding
    test_product_codes = test["stockcode"].copy()

    # Convert product identifiers into numeric model inputs
    train["stockcode"] = train["stockcode"].astype("category").cat.codes

    product_mapping = dict(
        zip(
            pd.read_csv(TRAIN_FILE)["stockcode"].astype("category").cat.categories,
            range(train["stockcode"].nunique())
        )
    )

    test["stockcode"] = test["stockcode"].map(product_mapping)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Save actual and predicted demand for further evaluation
    prediction_results = pd.DataFrame({
    "sales_date": test["sales_date"].values,
    "stockcode": test_product_codes.values,
    "actual_quantity": y_test.values,
    "predicted_quantity": predictions
    })

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nModel evaluation:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_DIR / "random_forest_demand.pkl")
    prediction_results.to_csv(METRICS_DIR / "forecast_predictions.csv", index=False)

    print("\nModel saved successfully.")
    print("Predictions saved successfully.")
    print("\nDemand forecasting training completed.")


if __name__ == "__main__":
    main()