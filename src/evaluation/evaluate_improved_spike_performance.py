
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 65)
print("RETAILSENSE - IMPROVED DEMAND SPIKE PERFORMANCE")
print("=" * 65)

BASE_DIR = Path(__file__).resolve().parents[2]

prediction_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "improved_gradient_boosting_predictions.csv"
)

spike_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "potential_demand_spikes.csv"
)

output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "improved_spike_forecasting_performance.csv"
)

predictions = pd.read_csv(prediction_path)
spikes = pd.read_csv(spike_path)

predictions["sales_date"] = pd.to_datetime(predictions["sales_date"])
spikes["sales_date"] = pd.to_datetime(spikes["sales_date"])

# Match spike records with test predictions
spike_keys = spikes[["sales_date", "stockcode"]].drop_duplicates()

df = predictions.merge(
    spike_keys.assign(is_spike=True),
    on=["sales_date", "stockcode"],
    how="left",
    validate="one_to_one"
)

df["is_spike"] = df["is_spike"].eq(True).astype(bool)

df["error"] = (
    df["predicted_quantity"] - df["actual_quantity"]
)

df["absolute_error"] = df["error"].abs()

print(f"\nTotal test predictions: {len(df)}")
print(f"Spike observations: {df['is_spike'].sum()}")
print(f"Normal observations: {(df['is_spike'] == False).sum()}")

# Evaluate each group
results = []

for label, group in [
    ("Normal Demand", df[~df["is_spike"]]),
    ("Demand Spikes", df[df["is_spike"]])
]:

    if len(group) == 0:
        continue

    actual = group["actual_quantity"]
    predicted = group["predicted_quantity"]

    results.append({
        "demand_type": label,
        "observations": len(group),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "mean_error": group["error"].mean(),
        "actual_mean": actual.mean(),
        "predicted_mean": predicted.mean()
    })

results_df = pd.DataFrame(results)

print("\nPERFORMANCE BY DEMAND TYPE")
print("-" * 65)
print(results_df.round(2).to_string(index=False))

# Calculate spike error contribution
total_absolute_error = df["absolute_error"].sum()
spike_absolute_error = df.loc[
    df["is_spike"], "absolute_error"
].sum()

if total_absolute_error > 0:
    spike_error_share = (
        spike_absolute_error / total_absolute_error
    ) * 100
else:
    spike_error_share = 0

print("\nERROR CONTRIBUTION")
print("-" * 65)
print(f"Total absolute error: {total_absolute_error:.2f}")
print(f"Spike absolute error: {spike_absolute_error:.2f}")
print(f"Spike share of total error: {spike_error_share:.2f}%")

# Save detailed output
df.to_csv(output_path, index=False)

print("\nDetailed results saved:")
print(output_path)

print("\nSPIKE PERFORMANCE ANALYSIS COMPLETED")
