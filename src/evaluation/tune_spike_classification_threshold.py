
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv(
    "data/features/spike_classification_dataset.csv"
)

df["sales_date"] = pd.to_datetime(df["sales_date"])

# --------------------------------------------------
# 2. Create chronological training/validation split
# --------------------------------------------------

validation_start = pd.Timestamp("2011-03-01")
test_start = pd.Timestamp("2011-07-25")

train = df[df["sales_date"] < validation_start].copy()

validation = df[
    (df["sales_date"] >= validation_start) &
    (df["sales_date"] < test_start)
].copy()

print("=" * 60)
print("SPIKE CLASSIFICATION - THRESHOLD TUNING")
print("=" * 60)

print("\nTraining observations:", len(train))
print("Validation observations:", len(validation))

print("Training spikes:", train["is_spike"].sum())
print("Validation spikes:", validation["is_spike"].sum())

# --------------------------------------------------
# 3. Select features
# --------------------------------------------------

numeric_features = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_mean_14",
    "demand_change_1",
    "demand_change_7",
    "demand_volatility",
    "weekday",
    "month",
    "year"
]

categorical_features = ["stockcode"]

feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
y_train = train["is_spike"]

X_validation = validation[feature_columns]
y_validation = validation["is_spike"]

# --------------------------------------------------
# 4. Build classifier
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)

classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ]
)

# --------------------------------------------------
# 5. Train on earlier observations
# --------------------------------------------------

print("\nTraining classifier...")

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Get validation probabilities
# --------------------------------------------------

probabilities = model.predict_proba(X_validation)[:, 1]

print("\nValidation PR-AUC:",
      round(
          average_precision_score(y_validation, probabilities),
          4
      ))

# --------------------------------------------------
# 7. Evaluate multiple thresholds
# --------------------------------------------------

thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.60,
    0.70, 0.80, 0.90
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_validation,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn
    })

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nTHRESHOLD COMPARISON")
print("-" * 80)

print(
    results_df.round(4).to_string(index=False)
)

# --------------------------------------------------
# 9. Select threshold using validation F1
# --------------------------------------------------

best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\nBEST VALIDATION THRESHOLD")
print("-" * 60)

print("Threshold:", best_row["threshold"])
print("Precision:", round(best_row["precision"], 4))
print("Recall:", round(best_row["recall"], 4))
print("F1-score:", round(best_row["f1_score"], 4))

# --------------------------------------------------
# 10. Save results
# --------------------------------------------------

output_path = Path(
    "artifacts/model_metrics/spike_threshold_comparison.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
print("\nThreshold tuning completed.")
