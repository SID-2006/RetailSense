
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "data_quality"
    / "country_sales_summary.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def visualize_country_sales():
    print("Creating country-wise revenue visualization...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    top_countries = (
        df.sort_values("revenue", ascending=False)
        .head(10)
        .sort_values("revenue", ascending=True)
    )

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=top_countries,
        x="revenue",
        y="country"
    )

    plt.title(
        "Top 10 Countries by Revenue",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Revenue (£)")
    plt.ylabel("Country")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "country_revenue.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")

    plt.show()

    print("\nVisualization saved:", output_file)


if __name__ == "__main__":
    visualize_country_sales()
