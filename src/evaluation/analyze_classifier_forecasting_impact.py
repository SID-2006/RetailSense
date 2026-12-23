
import pandas as pd
import numpy as np

from pathlib import Path

# --------------------------------------------------
# 1. Load predictions
# --------------------------------------------------

classifier_path = Path(
    "artifacts/model_metrics/final_spike_classification_predictions.csv"
)

regression_path = Path(
    "artifacts/model_metrics/improved_gradient_boosting_predictions.csv"
)

classifier_df = pd.read_csv(classifier_path)
regression_df = pd.read_csv(regression_path)

classifier_df["sales_date"] = pd.to_datetime(
    classifier_df["sales_date"]
)

regression_df["sales_date"] = pd.to_datetime(
    regression_df["sales_date"]
)

print("=" * 65)
print("RETAILSENSE - CLASSIFIER AND FORECASTING IMPACT ANALYSIS")
print("=" * 65)

# --------------------------------------------------
# 2. Merge predictions
# --------------------------------------------------

df = classifier_df.merge(
    regression_df,
    on=["stockcode", "sales_date"],
    how="inner",
    validate="one_to_one"
)

assert len(df) == len(classifier_df) == len(regression_df)

# Verify actual demand matches in both files
assert (
    df["quantity_sold"] == df["actual_quantity"]
).all()

# --------------------------------------------------
# 3. Calculate forecasting errors
# --------------------------------------------------

df["error"] = (
    df["predicted_quantity"] - df["actual_quantity"]
)

df["absolute_error"] = df["error"].abs()

df["squared_error"] = df["error"] ** 2

# --------------------------------------------------
# 4. Summary function
# --------------------------------------------------

def calculate_metrics(data):

    return {
        "observations": len(data),
        "actual_spikes": int(data["is_spike"].sum()),
        "MAE": data["absolute_error"].mean(),
        "RMSE": np.sqrt(data["squared_error"].mean()),
        "mean_error": data["error"].mean()
    }

# --------------------------------------------------
# 5. Compare classifier predictions
# --------------------------------------------------

print("\nCLASSIFIER-PREDICTED GROUPS")
print("-" * 65)

classifier_groups = df.groupby("predicted_spike")

for group, data in classifier_groups:

    label = "Predicted Spike" if group == 1 else "Predicted Normal"

    print(f"\n{label}")

    metrics = calculate_metrics(data)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}")

# --------------------------------------------------
# 6. Compare actual demand spike groups
# --------------------------------------------------

print("\n\nACTUAL DEMAND GROUPS")
print("-" * 65)

actual_groups = df.groupby("is_spike")

for group, data in actual_groups:

    label = "Actual Spike" if group == 1 else "Actual Normal"

    print(f"\n{label}")

    metrics = calculate_metrics(data)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}")

# --------------------------------------------------
# 7. Analyze classifier correctness
# --------------------------------------------------

print("\n\nCLASSIFIER OUTCOME ANALYSIS")
print("-" * 65)

df["classification_outcome"] = np.select(
    [
        (df["is_spike"] == 1) & (df["predicted_spike"] == 1),
        (df["is_spike"] == 0) & (df["predicted_spike"] == 1),
        (df["is_spike"] == 0) & (df["predicted_spike"] == 0),
        (df["is_spike"] == 1) & (df["predicted_spike"] == 0)
    ],
    [
        "True Positive",
        "False Positive",
        "True Negative",
        "False Negative"
    ],
    default="Unclassified"
)

outcome_summary = df.groupby(
    "classification_outcome"
).agg(
    observations=("absolute_error", "size"),
    average_absolute_error=("absolute_error", "mean"),
    average_actual_demand=("actual_quantity", "mean"),
    average_predicted_demand=("predicted_quantity", "mean")
).round(2)

print(outcome_summary)

# --------------------------------------------------
# 8. Save analysis
# --------------------------------------------------

output_path = Path(
    "artifacts/model_metrics/classifier_forecasting_impact.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nMerged observations:", len(df))
print("Saved analysis:", output_path)

print("\nAnalysis completed successfully.")
