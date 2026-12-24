
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANOMALY_DIR = PROJECT_ROOT / "artifacts" / "anomalies"
VISUAL_DIR = ANOMALY_DIR / "visualizations"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    print("=" * 60)
    print("RETAILSENSE - ANOMALY VISUALIZATIONS")
    print("=" * 60)

    comparison = pd.read_csv(
        ANOMALY_DIR / "anomaly_method_comparison.csv"
    )

    isolation = pd.read_csv(
        ANOMALY_DIR / "isolation_forest_anomalies.csv"
    )

    lof = pd.read_csv(
        ANOMALY_DIR / "lof_anomalies.csv"
    )

    # 1. Anomaly count comparison.
    transaction_methods = comparison[
        comparison["detection_level"] == "Transaction"
    ]

    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=transaction_methods,
        x="method",
        y="anomalies",
    )
    plt.title("Transaction Anomaly Detection Comparison")
    plt.xlabel("Detection Method")
    plt.ylabel("Flagged Transactions")
    plt.tight_layout()
    plt.savefig(
        VISUAL_DIR / "transaction_anomaly_comparison.png",
        dpi=300,
    )
    plt.close()

    # 2. Isolation Forest score distribution.
    plt.figure(figsize=(9, 5))
    sns.histplot(
        isolation["anomaly_score"],
        bins=40,
        kde=True,
    )
    plt.title("Isolation Forest Anomaly Score Distribution")
    plt.xlabel("Anomaly Score (lower = more anomalous)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(
        VISUAL_DIR / "isolation_forest_score_distribution.png",
        dpi=300,
    )
    plt.close()

    # 3. LOF product-day anomaly timeline.
    lof["sales_date"] = pd.to_datetime(lof["sales_date"])

    plt.figure(figsize=(12, 6))

    sns.scatterplot(
        data=lof,
        x="sales_date",
        y="quantity_sold",
        hue="stockcode",
        size="lof_score",
        sizes=(30, 120),
    )

    plt.title("LOF-Detected Product Demand Anomalies")
    plt.xlabel("Sales Date")
    plt.ylabel("Quantity Sold")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        VISUAL_DIR / "lof_demand_anomaly_timeline.png",
        dpi=300,
    )
    plt.close()

    print("\nVisualizations generated:")
    for file in sorted(VISUAL_DIR.glob("*.png")):
        if file.name in [
            "transaction_anomaly_comparison.png",
            "isolation_forest_score_distribution.png",
            "lof_demand_anomaly_timeline.png",
        ]:
            print(file.name)

    print("\nVisualization process completed.")


if __name__ == "__main__":
    main()
