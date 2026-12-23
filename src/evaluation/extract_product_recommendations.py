import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "filtered_association_rules.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "product_recommendations.csv"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - PRODUCT RECOMMENDATION EXTRACTION")
    print("=" * 60)

    rules = pd.read_csv(INPUT_FILE)

    # Keep only one-product to one-product associations.
    recommendations = rules[
        (~rules["antecedent_products"].str.contains(",", na=False))
        & (~rules["consequent_products"].str.contains(",", na=False))
    ].copy()

    recommendations = recommendations.sort_values(
        by=["confidence", "lift", "support"],
        ascending=False
    )

    recommendations.to_csv(OUTPUT_FILE, index=False)

    print(f"Total evaluated rules: {len(rules):,}")
    print(f"Single-product recommendations: {len(recommendations):,}")

    print("\nTop 15 product recommendations:")

    print(
        recommendations[
            [
                "antecedent_products",
                "consequent_products",
                "support",
                "confidence",
                "lift"
            ]
        ].head(15).to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()