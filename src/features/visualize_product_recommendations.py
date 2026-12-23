import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "product_recommendations.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "top_product_recommendations.png"
)


def main():
    recommendations = pd.read_csv(INPUT_FILE)

    top_recommendations = recommendations.nlargest(
        15, "confidence"
    ).copy()

    top_recommendations["recommendation"] = (
        top_recommendations["antecedent_products"]
        + " → "
        + top_recommendations["consequent_products"]
    )

    top_recommendations = top_recommendations.sort_values(
        "confidence"
    )

    plt.figure(figsize=(13, 9))

    plt.barh(
        top_recommendations["recommendation"],
        top_recommendations["confidence"] * 100
    )

    plt.xlabel("Confidence (%)")
    plt.ylabel("Product Association")
    plt.title("Top 15 Product Recommendations by Confidence")

    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close()

    print("Product recommendation visualization created.")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()