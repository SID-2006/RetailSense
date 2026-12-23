
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error

print("=" * 60)
print("RETAILSENSE - GRADIENT BOOSTING ERROR ANALYSIS")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

prediction_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "gradient_boosting_predictions.csv"
)

df = pd.read_csv(prediction_path)

# Calculate prediction errors
df["error"] = df["predicted_quantity"] - df["actual_quantity"]
df["absolute_error"] = df["error"].abs()

# Overall analysis
print("\nOverall error analysis:")

print(f"Total predictions: {len(df)}")
print(f"MAE: {mean_absolute_error(df['actual_quantity'], df['predicted_quantity']):.2f}")
print(f"Mean error (bias): {df['error'].mean():.2f}")
print(f"Average actual demand: {df['actual_quantity'].mean():.2f}")
print(f"Average predicted demand: {df['predicted_quantity'].mean():.2f}")

# Product-wise analysis
print("\nProduct-wise error analysis:")

product_analysis = df.groupby("stockcode").agg(
    actual_mean=("actual_quantity", "mean"),
    predicted_mean=("predicted_quantity", "mean"),
    mean_error=("error", "mean"),
    mae=("absolute_error", "mean"),
    max_actual=("actual_quantity", "max"),
    max_predicted=("predicted_quantity", "max")
)

print(product_analysis.round(2).to_string())

# Error distribution
print("\nError distribution:")

print(df["absolute_error"].describe().round(2))

# Identify largest prediction errors
print("\nTop 10 largest prediction errors:")

top_errors = df.nlargest(10, "absolute_error")[
    [
        "sales_date",
        "stockcode",
        "actual_quantity",
        "predicted_quantity",
        "error",
        "absolute_error"
    ]
]

print(top_errors.to_string(index=False))

# Save detailed analysis
output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "gradient_boosting_error_analysis.csv"
)

product_analysis.to_csv(output_path)

print(f"\nError analysis saved to: {output_path}")
print("\nAnalysis completed successfully.")
