
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 60)
print("RETAILSENSE - FORECASTING MODEL COMPARISON")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

test_path = BASE_DIR / "data" / "features" / "forecast_test.csv"
rf_path = BASE_DIR / "artifacts" / "model_metrics" / "forecast_predictions.csv"
gb_path = BASE_DIR / "artifacts" / "model_metrics" / "gradient_boosting_predictions.csv"

test_df = pd.read_csv(test_path)
rf_df = pd.read_csv(rf_path)
gb_df = pd.read_csv(gb_path)

# Generate baseline predictions
test_df["lag1_prediction"] = test_df["lag_1"]
test_df["lag7_prediction"] = test_df["lag_7"]

# Standardize prediction columns
rf_df = rf_df.rename(columns={"predicted_quantity": "random_forest"})
gb_df = gb_df.rename(columns={"predicted_quantity": "gradient_boosting"})

# Merge all predictions using product and date
comparison = test_df[
    ["sales_date", "stockcode", "quantity_sold",
     "lag1_prediction", "lag7_prediction"]
].copy()

comparison = comparison.rename(
    columns={"quantity_sold": "actual_quantity"}
)

comparison = comparison.merge(
    rf_df[["sales_date", "stockcode", "random_forest"]],
    on=["sales_date", "stockcode"],
    how="inner"
)

comparison = comparison.merge(
    gb_df[["sales_date", "stockcode", "gradient_boosting"]],
    on=["sales_date", "stockcode"],
    how="inner"
)

models = {
    "Lag-1 Baseline": "lag1_prediction",
    "Lag-7 Baseline": "lag7_prediction",
    "Random Forest": "random_forest",
    "Hist Gradient Boosting": "gradient_boosting"
}

print(f"\nMatched prediction rows: {len(comparison)}")

results = []

for stockcode, group in comparison.groupby("stockcode"):

    actual = group["actual_quantity"]

    for model_name, prediction_column in models.items():

        predicted = group[prediction_column]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))

        results.append({
            "stockcode": stockcode,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse
        })

results_df = pd.DataFrame(results)

print("\nProduct-wise model comparison:")
print(
    results_df.round(2).to_string(index=False)
)

print("\nAverage metrics across products:")
summary = results_df.groupby("model")[["MAE", "RMSE"]].mean()
print(summary.round(2))

output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "all_models_product_comparison.csv"
)

results_df.to_csv(output_path, index=False)

print(f"\nComparison saved to: {output_path}")
print("\nComparison completed successfully.")
