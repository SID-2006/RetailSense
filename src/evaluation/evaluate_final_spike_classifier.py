
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

THRESHOLD = 0.50

df = pd.read_csv(
    "data/features/spike_classification_dataset.csv"
)

df["sales_date"] = pd.to_datetime(df["sales_date"])

split_date = pd.Timestamp("2011-07-25")

train = df[df["sales_date"] < split_date].copy()
test = df[df["sales_date"] >= split_date].copy()

# --------------------------------------------------
# 2. Features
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
X_test = test[feature_columns]

y_train = train["is_spike"]
y_test = test["is_spike"]

# --------------------------------------------------
# 3. Preprocessing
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

# --------------------------------------------------
# 4. Model
# --------------------------------------------------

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
# 5. Train on all pre-test observations
# --------------------------------------------------

print("=" * 60)
print("RETAILSENSE - FINAL SPIKE CLASSIFIER EVALUATION")
print("=" * 60)

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

print("Training spikes:", y_train.sum())
print("Testing spikes:", y_test.sum())

print("\nTraining final classifier...")

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Predictions using locked threshold
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

# --------------------------------------------------
# 7. Evaluation
# --------------------------------------------------

print("\nLocked threshold:", THRESHOLD)

print("\nAccuracy:",
      round(accuracy_score(y_test, predictions), 4))

print("Precision:",
      round(precision_score(y_test, predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, predictions, zero_division=0), 4))

print("F1-score:",
      round(f1_score(y_test, predictions, zero_division=0), 4))

print("PR-AUC:",
      round(average_precision_score(y_test, probabilities), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Normal Demand", "Demand Spike"],
        zero_division=0
    )
)

# --------------------------------------------------
# 8. Save artifacts
# --------------------------------------------------

model_path = Path("artifacts/models/final_spike_classifier.pkl")

output_path = Path(
    "artifacts/model_metrics/final_spike_classification_predictions.csv"
)

model_path.parent.mkdir(parents=True, exist_ok=True)
output_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_path)

results = test[
    ["stockcode", "sales_date", "quantity_sold", "is_spike"]
].copy()

results["spike_probability"] = probabilities
results["predicted_spike"] = predictions
results["threshold"] = THRESHOLD

results.to_csv(output_path, index=False)

print("\nModel saved:", model_path)
print("Predictions saved:", output_path)

print("\nFinal evaluation completed.")
