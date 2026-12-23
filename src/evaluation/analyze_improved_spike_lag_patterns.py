
import pandas as pd
import numpy as np

from pathlib import Path

print("=" * 65)
print("RETAILSENSE - IMPROVED SPIKE LAG PATTERN ANALYSIS")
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
    / "improved_spike_lag_pattern_analysis.csv"
)

predictions = pd.read_csv(prediction_path)
spikes = pd.read_csv(spike_path)

predictions["sales_date"] = pd.to_datetime(
    predictions["sales_date"]
)

spikes["sales_date"] = pd.to_datetime(
    spikes["sales_date"]
)

# Load historical demand features
features_path = (
    BASE_DIR / "data" / "features"
    / "forecasting_dataset.csv"
)

features = pd.read_csv(features_path)

features["sales_date"] = pd.to_datetime(
    features["sales_date"]
)

features = features.sort_values(
    ["stockcode", "sales_date"]
).copy()

grouped = features.groupby("stockcode")["quantity_sold"]

# Calculate historical signals using past observations only
features["lag_1"] = grouped.shift(1)
features["lag_7"] = grouped.shift(7)
features["lag_14"] = grouped.shift(14)

features["rolling_mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

features["rolling_mean_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(14).mean()
)

# Match test predictions with exploratory spike records
spike_keys = spikes[
    ["sales_date", "stockcode"]
].drop_duplicates()

spike_predictions = predictions.merge(
    spike_keys.assign(is_spike=True),
    on=["sales_date", "stockcode"],
    how="inner",
    validate="one_to_one"
)

# Attach historical features
spike_analysis = spike_predictions.merge(
    features[
        [
            "sales_date",
            "stockcode",
            "lag_1",
            "lag_7",
            "lag_14",
            "rolling_mean_7",
            "rolling_mean_14"
        ]
    ],
    on=["sales_date", "stockcode"],
    how="left",
    validate="one_to_one"
)

spike_analysis["prediction_error"] = (
    spike_analysis["predicted_quantity"]
    - spike_analysis["actual_quantity"]
)

spike_analysis["absolute_error"] = (
    spike_analysis["prediction_error"].abs()
)

print(f"\nTest-period spike observations: {len(spike_analysis)}")

print("\nSPIKE HISTORICAL SIGNALS")
print("-" * 65)

signal_columns = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14"
]

print(
    spike_analysis[signal_columns]
    .describe()
    .round(2)
    .to_string()
)

print("\nTOP 15 SPIKE PREDICTION ERRORS")
print("-" * 65)

top_errors = spike_analysis.nlargest(
    15, "absolute_error"
)[
    [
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
]

print(top_errors.round(2).to_string(index=False))

# Save detailed analysis
spike_analysis.to_csv(
    output_path,
    index=False
)

print("\nAnalysis saved:")
print(output_path)

print("\nSPIKE LAG ANALYSIS COMPLETED")
