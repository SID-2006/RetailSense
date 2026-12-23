
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRANSACTIONS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"
)

RULES_FILE = (
    PROJECT_ROOT / "artifacts" / "model_metrics" / "association_rules.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"

OUTPUT_FILE = OUTPUT_DIR / "enriched_association_rules.csv"


def main():
    print("=" * 60)
    print("RETAILSENSE - ASSOCIATION RULE ENRICHMENT")
    print("=" * 60)

    transactions = pd.read_csv(
        TRANSACTIONS_FILE,
        usecols=["stockcode", "description"]
    )

    product_lookup = (
        transactions.dropna(subset=["description"])
        .drop_duplicates(subset=["stockcode"])
        .set_index("stockcode")["description"]
        .to_dict()
    )

    rules = pd.read_csv(RULES_FILE)

    def get_description(codes):
        return ", ".join(
            f"{code}: {product_lookup.get(code, 'Unknown product')}"
            for code in codes.split(", ")
        )

    rules["antecedent_products"] = rules["antecedents"].apply(
        get_description
    )

    rules["consequent_products"] = rules["consequents"].apply(
        get_description
    )

    rules = rules.sort_values(
        by=["lift", "confidence", "support"],
        ascending=False
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rules.to_csv(OUTPUT_FILE, index=False)

    print(f"\nEnriched rules: {len(rules):,}")

    print("\nTop 10 enriched association rules:")

    print(
        rules[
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
