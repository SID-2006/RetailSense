
import pandas as pd
from pathlib import Path

print("=" * 60)
print("RETAILSENSE - SPIKE LAG PATTERN ANALYSIS")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

prediction_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "gradient_boosting_predictions.csv"
)

test_path = (
    BASE_DIR / "data" / "features"
    / "forecast_test.csv"
)

spike_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "potential_demand_spikes.csv"
)

predictions = pd.read_csv(prediction_path)
test_df = pd.read_csv(test_path)
spikes = pd.read_csv(spike_path)

for df in [predictions, test_df, spikes]:
    df["sales_date"] = pd.to_datetime(df["sales_date"])

# Identify spikes present in the test predictions
spike_keys = spikes[["sales_date", "stockcode"]].drop_duplicates()

spike_predictions = predictions.merge(
    spike_keys,
    on=["sales_date", "stockcode"],
    how="inner"
)

# Attach lag information from test dataset
lag_columns = [
    "sales_date",
    "stockcode",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14"
]

spike_analysis = spike_predictions.merge(
    test_df[lag_columns],
    on=["sales_date", "stockcode"],
    how="left"
)

spike_analysis["prediction_error"] = (
    spike_analysis["predicted_quantity"]
    - spike_analysis["actual_quantity"]
)

spike_analysis["absolute_error"] = (
    spike_analysis["prediction_error"].abs()
)

# Sort by actual demand
spike_analysis = spike_analysis.sort_values(
    "actual_quantity",
    ascending=False
)

print(f"\nTest spikes analyzed: {len(spike_analysis)}")

print("\nSpike observations and their historical demand patterns:")

columns = [
    "sales_date",
    "stockcode",
    "actual_quantity",
    "predicted_quantity",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "prediction_error"
]

print(
    spike_analysis[columns]
    .round(2)
    .to_string(index=False)
)

print("\nAverage lag patterns:")

summary = spike_analysis[
    [
        "actual_quantity",
        "predicted_quantity",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_mean_7",
        "rolling_mean_14"
    ]
].mean()

print(summary.round(2).to_string())

# Save detailed analysis
output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "spike_lag_pattern_analysis.csv"
)

spike_analysis.to_csv(output_path, index=False)

print(f"\nAnalysis saved to: {output_path}")
print("\nInvestigation completed successfully.")
