import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_segments.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"


def visualize_segments():
    segments = pd.read_csv(INPUT_FILE)
    segment_counts = segments["segment"].value_counts()

    plt.figure(figsize=(10, 6))
    plt.bar(segment_counts.index, segment_counts.values, edgecolor="black")
    plt.title("Customer Distribution Across Segments")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    output_file = OUTPUT_DIR / "customer_segment_distribution.png"
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Chart saved to: {output_file}")


def visualize_segment_profiles():
    segments = pd.read_csv(INPUT_FILE)

    profile = segments.groupby("segment").agg(
        customers=("customer_id", "count"),
        median_recency=("recency", "median"),
        median_frequency=("frequency", "median"),
        median_monetary=("monetary", "median"),
    )

    metrics = [
        ("median_recency", "Median Recency (Days)", "Customer Recency by Segment"),
        ("median_frequency", "Median Number of Invoices", "Customer Frequency by Segment"),
        ("median_monetary", "Median Spending (£)", "Customer Spending by Segment"),
    ]

    for column, ylabel, title in metrics:
        plt.figure(figsize=(10, 6))
        plt.bar(profile.index, profile[column], edgecolor="black")
        plt.title(title)
        plt.xlabel("Customer Segment")
        plt.ylabel(ylabel)
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()

        filename = column + "_by_segment.png"
        output_file = OUTPUT_DIR / filename
        plt.savefig(output_file, dpi=300)
        plt.close()

        print(f"Chart saved: {output_file}")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    visualize_segments()
    visualize_segment_profiles()