
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "product_sales_summary.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def visualize_product_quantity():
    print("Creating top product quantity visualization...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    # Exclude identified non-merchandise entries
    excluded_codes = ["M", "DOT", "POST", "AMAZONFEE", "B", "ADJUST"]
    df["stockcode"] = df["stockcode"].astype(str)

    merchandise = df[~df["stockcode"].isin(excluded_codes)]

    top_products = (
        merchandise.sort_values("quantity_sold", ascending=False)
        .head(10)
        .sort_values("quantity_sold", ascending=True)
    )

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=top_products,
        x="quantity_sold",
        y="description"
    )

    plt.title(
        "Top 10 Merchandise Products by Quantity Sold",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Total Quantity Sold")
    plt.ylabel("Product")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "top_products_quantity.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")

    plt.show()

    print("\nVisualization saved:", output_file)


if __name__ == "__main__":
    visualize_product_quantity()
