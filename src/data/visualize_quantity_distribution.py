
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def visualize_quantity_distribution():
    print("Creating improved quantity distribution visualization...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        usecols=["quantity"],
        nrows=200_000
    )

    percentile_99 = df["quantity"].quantile(0.99)

    # Filter only for visualization, not for the original dataset
    plot_df = df[df["quantity"] <= percentile_99]

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=plot_df,
        x="quantity",
        bins=50
    )

    plt.title(
        "Transaction Quantity Distribution (99th Percentile)",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Quantity per Transaction Line")
    plt.ylabel("Number of Transaction Lines")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "quantity_distribution_zoomed.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    print("Total sample rows:", len(df))
    print("Rows displayed:", len(plot_df))
    print("Median quantity:", df["quantity"].median())
    print("Mean quantity:", round(df["quantity"].mean(), 2))
    print("99th percentile:", percentile_99)
    print("Maximum quantity:", df["quantity"].max())
    print("\nVisualization saved:", output_file)


if __name__ == "__main__":
    visualize_quantity_distribution()
