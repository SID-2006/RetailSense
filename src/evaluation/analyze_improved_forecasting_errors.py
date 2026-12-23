
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 65)
print("RETAILSENSE - IMPROVED FORECASTING ERROR ANALYSIS")
print("=" * 65)

BASE_DIR = Path(__file__).resolve().parents[2]

prediction_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "improved_gradient_boosting_predictions.csv"
)

output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "improved_gradient_boosting_error_analysis.csv"
)

df = pd.read_csv(prediction_path)
df["sales_date"] = pd.to_datetime(df["sales_date"])

# Calculate prediction errors
df["error"] = df["predicted_quantity"] - df["actual_quantity"]
df["absolute_error"] = df["error"].abs()

print(f"\nTotal predictions: {len(df)}")

# 1. Overall error analysis
print("\n1. OVERALL ERROR ANALYSIS")
print("-" * 65)

print(f"MAE: {df['absolute_error'].mean():.2f}")
print(f"Mean error: {df['error'].mean():.2f}")
print(f"Actual average demand: {df['actual_quantity'].mean():.2f}")
print(f"Predicted average demand: {df['predicted_quantity'].mean():.2f}")
print(f"Median absolute error: {df['absolute_error'].median():.2f}")
print(f"90th percentile absolute error: {df['absolute_error'].quantile(0.90):.2f}")
print(f"Maximum absolute error: {df['absolute_error'].max():.2f}")

# 2. Product-wise error analysis
print("\n2. PRODUCT-WISE ERROR ANALYSIS")
print("-" * 65)

product_analysis = (
    df.groupby("stockcode")
    .agg(
        predictions=("actual_quantity", "count"),
        actual_mean=("actual_quantity", "mean"),
        predicted_mean=("predicted_quantity", "mean"),
        mean_error=("error", "mean"),
        MAE=("absolute_error", "mean"),
        RMSE=("error", lambda x: np.sqrt((x ** 2).mean())),
        max_absolute_error=("absolute_error", "max")
    )
    .reset_index()
)

print(product_analysis.round(2).to_string(index=False))

# 3. Monthly error analysis
print("\n3. MONTHLY ERROR ANALYSIS")
print("-" * 65)

df["month"] = df["sales_date"].dt.to_period("M").astype(str)

monthly_analysis = (
    df.groupby("month")
    .agg(
        predictions=("actual_quantity", "count"),
        actual_total=("actual_quantity", "sum"),
        predicted_total=("predicted_quantity", "sum"),
        mean_error=("error", "mean"),
        MAE=("absolute_error", "mean")
    )
    .reset_index()
)

print(monthly_analysis.round(2).to_string(index=False))

# 4. Overprediction and underprediction
print("\n4. PREDICTION DIRECTION")
print("-" * 65)

overpredictions = (df["error"] > 0).sum()
underpredictions = (df["error"] < 0).sum()
exact_predictions = (df["error"] == 0).sum()

print(f"Overpredictions: {overpredictions}")
print(f"Underpredictions: {underpredictions}")
print(f"Exact predictions: {exact_predictions}")

# 5. Largest prediction errors
print("\n5. TOP 15 LARGEST PREDICTION ERRORS")
print("-" * 65)

top_errors = df.nlargest(15, "absolute_error")[
    [
        "sales_date",
        "stockcode",
        "actual_quantity",
        "predicted_quantity",
        "error",
        "absolute_error"
    ]
]

print(top_errors.round(2).to_string(index=False))

# 6. Save detailed analysis
product_analysis.to_csv(output_path, index=False)

print("\nProduct-level error analysis saved:")
print(output_path)

print("\nERROR ANALYSIS COMPLETED")
