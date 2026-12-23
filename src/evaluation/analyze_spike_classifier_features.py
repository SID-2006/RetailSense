
import pandas as pd
import joblib

from pathlib import Path

# --------------------------------------------------
# 1. Load trained classifier
# --------------------------------------------------

model = joblib.load(
    "artifacts/models/final_spike_classifier.pkl"
)

# --------------------------------------------------
# 2. Extract feature importance
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

# --------------------------------------------------
# 3. Display feature importance
# --------------------------------------------------

print("=" * 65)
print("RETAILSENSE - SPIKE CLASSIFIER FEATURE IMPORTANCE")
print("=" * 65)

print("\nTOP 20 FEATURES")
print("-" * 65)

print(
    importance_df.head(20).round(5).to_string(index=False)
)

# --------------------------------------------------
# 4. Aggregate feature importance by category
# --------------------------------------------------

importance_df["feature_category"] = (
    importance_df["feature"]
    .str.replace("numeric__", "", regex=False)
    .str.replace("categorical__", "", regex=False)
)

category_importance = importance_df.copy()

category_importance["category"] = category_importance[
    "feature"
].apply(
    lambda x:
        "Product Identity" if x.startswith("categorical__")
        else "Historical Demand" if any(
            name in x for name in [
                "lag_",
                "rolling_",
                "demand_change",
                "demand_volatility"
            ]
        )
        else "Calendar"
)

category_summary = category_importance.groupby(
    "category"
)["importance"].sum().sort_values(ascending=False)

print("\nFEATURE CATEGORY IMPORTANCE")
print("-" * 65)

print(category_summary.round(5))

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

output_path = Path(
    "artifacts/model_metrics/spike_classifier_feature_importance.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

importance_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("\nFeature importance analysis completed.")
