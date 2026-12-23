
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)

# Load final classifier predictions
df = pd.read_csv(
    "artifacts/model_metrics/final_spike_classification_predictions.csv"
)

df["sales_date"] = pd.to_datetime(df["sales_date"])

output_dir = Path("artifacts/eda")
output_dir.mkdir(parents=True, exist_ok=True)

actual = df["is_spike"]
predicted = df["predicted_spike"]
probabilities = df["spike_probability"]

# --------------------------------------------------
# 1. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(actual, predicted)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Spike"]
)

disp.plot(values_format="d")

plt.title("Spike Classifier - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    output_dir / "spike_classifier_confusion_matrix.png",
    dpi=300
)

plt.close()

print("Saved: spike_classifier_confusion_matrix.png")


# --------------------------------------------------
# 2. PRECISION-RECALL CURVE
# --------------------------------------------------

precision, recall, thresholds = precision_recall_curve(
    actual,
    probabilities
)

pr_auc = average_precision_score(actual, probabilities)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"Random Forest (PR-AUC = {pr_auc:.3f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Spike Classifier - Precision Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "spike_classifier_precision_recall.png",
    dpi=300
)

plt.close()

print("Saved: spike_classifier_precision_recall.png")


# --------------------------------------------------
# 3. SPIKE DETECTION TIMELINE
# --------------------------------------------------

df["result"] = "True Negative"

df.loc[
    (actual == 0) & (predicted == 1),
    "result"
] = "False Positive"

df.loc[
    (actual == 1) & (predicted == 0),
    "result"
] = "False Negative"

df.loc[
    (actual == 1) & (predicted == 1),
    "result"
] = "True Positive"

colors = {
    "True Negative": "gray",
    "False Positive": "orange",
    "False Negative": "red",
    "True Positive": "green"
}

plt.figure(figsize=(15, 6))

for result, group in df.groupby("result"):
    plt.scatter(
        group["sales_date"],
        group["stockcode"].astype(str),
        label=result,
        color=colors[result],
        s=35,
        alpha=0.8
    )

plt.xlabel("Date")
plt.ylabel("Product")
plt.title("Random Forest Spike Classifier - Detection Timeline")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_dir / "spike_classifier_detection_timeline.png",
    dpi=300
)

plt.close()

print("Saved: spike_classifier_detection_timeline.png")


# --------------------------------------------------
# 4. ACTUAL VS PREDICTED SPIKE COUNTS
# --------------------------------------------------

actual_counts = [
    (actual == 0).sum(),
    (actual == 1).sum()
]

predicted_counts = [
    (predicted == 0).sum(),
    (predicted == 1).sum()
]

positions = [0, 1]
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    [p - width / 2 for p in positions],
    actual_counts,
    width,
    label="Actual"
)

plt.bar(
    [p + width / 2 for p in positions],
    predicted_counts,
    width,
    label="Predicted"
)

plt.xticks(positions, ["Normal Demand", "Demand Spike"])
plt.ylabel("Number of Observations")
plt.title("Actual vs Predicted Spike Classification Counts")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "spike_classifier_actual_vs_predicted_counts.png",
    dpi=300
)

plt.close()

print("Saved: spike_classifier_actual_vs_predicted_counts.png")

print("\nSpike classifier visualizations completed.")
print(f"Total observations: {len(df)}")
print(f"Actual spikes: {actual.sum()}")
print(f"Predicted spikes: {predicted.sum()}")
print(f"PR-AUC: {pr_auc:.4f}")
