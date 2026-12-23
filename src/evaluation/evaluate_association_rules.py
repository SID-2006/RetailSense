
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "enriched_association_rules.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "filtered_association_rules.csv"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - ASSOCIATION RULE EVALUATION")
    print("=" * 60)

    rules = pd.read_csv(INPUT_FILE)

    print(f"Total rules: {len(rules):,}")

    filtered_rules = rules[
        (rules["support"] >= 0.01)
        & (rules["confidence"] >= 0.30)
        & (rules["lift"] > 1.0)
    ].copy()

    filtered_rules = filtered_rules.sort_values(
        by=["lift", "confidence", "support"],
        ascending=False
    )

    filtered_rules.to_csv(OUTPUT_FILE, index=False)

    print(f"\nRules after filtering: {len(filtered_rules):,}")

    print("\nEvaluation summary:")
    print(f"Average support: {filtered_rules['support'].mean():.4f}")
    print(f"Average confidence: {filtered_rules['confidence'].mean():.4f}")
    print(f"Average lift: {filtered_rules['lift'].mean():.2f}")

    print("\nTop 10 evaluated rules:")

    print(
        filtered_rules[
            [
                "antecedent_products",
                "consequent_products",
                "support",
                "confidence",
                "lift"
            ]
        ].head(10).to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
