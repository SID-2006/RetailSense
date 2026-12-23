import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILES = [
    "data/features/market_basket.csv",
    "artifacts/model_metrics/frequent_itemsets.csv",
    "artifacts/model_metrics/association_rules.csv",
    "artifacts/business_analysis/enriched_association_rules.csv",
    "artifacts/business_analysis/filtered_association_rules.csv",
    "artifacts/business_analysis/product_recommendations.csv",
    "artifacts/business_analysis/market_basket_analysis_report.md",
    "artifacts/business_analysis/top_product_recommendations.png",
]


def main():
    print("=" * 60)
    print("RETAILSENSE - DAY 5 FINAL VALIDATION")
    print("=" * 60)

    all_passed = True

    print("\n1. Checking required files...")

    for file in FILES:
        exists = (PROJECT_ROOT / file).exists()
        print(f"{'PASS' if exists else 'FAIL'}: {file}")

        if not exists:
            all_passed = False

    print("\n2. Checking output consistency...")

    itemsets = pd.read_csv(
        PROJECT_ROOT / "artifacts/model_metrics/frequent_itemsets.csv"
    )

    rules = pd.read_csv(
        PROJECT_ROOT / "artifacts/model_metrics/association_rules.csv"
    )

    filtered = pd.read_csv(
        PROJECT_ROOT / "artifacts/business_analysis/filtered_association_rules.csv"
    )

    recommendations = pd.read_csv(
        PROJECT_ROOT / "artifacts/business_analysis/product_recommendations.csv"
    )

    checks = {
        "Frequent itemsets": len(itemsets) == 1336,
        "Association rules": len(rules) == 1688,
        "Filtered rules": len(filtered) == 906,
        "Single-product recommendations": len(recommendations) == 489,
        "All filtered rules meet thresholds": (
            (filtered["support"] >= 0.01).all()
            and (filtered["confidence"] >= 0.30).all()
            and (filtered["lift"] > 1.0).all()
        ),
        "Recommendations have single products": (
            ~recommendations["antecedent_products"].str.contains(",", na=False)
        ).all() and (
            ~recommendations["consequent_products"].str.contains(",", na=False)
        ).all(),
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    print("FINAL RESULT:", "PASS" if all_passed else "FAIL")
    print("=" * 60)


if __name__ == "__main__":
    main()