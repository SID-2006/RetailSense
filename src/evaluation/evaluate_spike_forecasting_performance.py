
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 60)
print("RETAILSENSE - SPIKE VS NORMAL FORECASTING PERFORMANCE")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

prediction_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "gradient_boosting_predictions.csv"
)

spike_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "potential_demand_spikes.csv"
)

predictions = pd.read_csv(prediction_path)
spikes = pd.read_csv(spike_path)

# Standardize date columns
predictions["sales_date"] = pd.to_datetime(predictions["sales_date"])
spikes["sales_date"] = pd.to_datetime(spikes["sales_date"])

# Identify spike observations using product and date
spike_keys = spikes[["sales_date", "stockcode"]].drop_duplicates()

predictions = predictions.merge(
    spike_keys.assign(is_spike=True),
    on=["sales_date", "stockcode"],
    how="left"
)

predictions["is_spike"] = predictions["is_spike"].fillna(False)

# Calculate errors
predictions["error"] = (
    predictions["predicted_quantity"]
    - predictions["actual_quantity"]
)

predictions["absolute_error"] = predictions["error"].abs()

# Evaluate spike and normal observations
print("\nObservation counts:")
print(predictions["is_spike"].value_counts().rename({
    True: "Spike",
    False: "Normal"
}).to_string())

print("\nPerformance comparison:")

results = []

for category, group in predictions.groupby("is_spike"):

    actual = group["actual_quantity"]
    predicted = group["predicted_quantity"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    bias = (predicted - actual).mean()

    results.append({
        "category": "Spike" if category else "Normal",
        "observations": len(group),
        "MAE": mae,
        "RMSE": rmse,
        "Mean_Error": bias
    })

results_df = pd.DataFrame(results)

print(results_df.round(2).to_string(index=False))

# Compare average actual and predicted demand
print("\nDemand comparison:")

demand_summary = predictions.groupby("is_spike").agg(
    actual_mean=("actual_quantity", "mean"),
    predicted_mean=("predicted_quantity", "mean"),
    actual_max=("actual_quantity", "max"),
    predicted_max=("predicted_quantity", "max")
)

demand_summary.index = ["Normal", "Spike"]

print(demand_summary.round(2).to_string())

# Save results
output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "spike_forecasting_performance.csv"
)

results_df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
print("\nEvaluation completed successfully.")
