
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def visualize_revenue_distribution():
    print("Creating revenue distribution visualization...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        usecols=["revenue"],
        nrows=200_000
    )

    percentile_99 = df["revenue"].quantile(0.99)
    plot_df = df[df["revenue"] <= percentile_99]

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=plot_df,
        x="revenue",
        bins=50
    )

    plt.title(
        "Revenue per Transaction Line (99th Percentile)",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Revenue per Transaction Line (£)")
    plt.ylabel("Number of Transaction Lines")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "revenue_distribution.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()

    print("Total sample rows:", len(df))
    print("Rows displayed:", len(plot_df))
    print("Median revenue:", round(df["revenue"].median(), 2))
    print("Mean revenue:", round(df["revenue"].mean(), 2))
    print("99th percentile:", round(percentile_99, 2))
    print("Maximum revenue:", round(df["revenue"].max(), 2))
    print("\nVisualization saved:", output_file)


if __name__ == "__main__":
    visualize_revenue_distribution()
