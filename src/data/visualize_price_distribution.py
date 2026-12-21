
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def visualize_price_distribution():
    print("Creating product price distribution visualization...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        usecols=["price"],
        nrows=200_000
    )

    percentile_99 = df["price"].quantile(0.99)

    plot_df = df[df["price"] <= percentile_99]

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=plot_df,
        x="price",
        bins=50
    )

    plt.title(
        "Product Unit Price Distribution (99th Percentile)",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Unit Price (£)")
    plt.ylabel("Number of Transaction Lines")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "price_distribution.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    print("Total sample rows:", len(df))
    print("Rows displayed:", len(plot_df))
    print("Median price:", round(df["price"].median(), 2))
    print("Mean price:", round(df["price"].mean(), 2))
    print("99th percentile:", round(percentile_99, 2))
    print("Maximum price:", round(df["price"].max(), 2))
    print("\nVisualization saved:", output_file)


if __name__ == "__main__":
    visualize_price_distribution()
