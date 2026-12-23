import pandas as pd
from pathlib import Path
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "features" / "market_basket.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "model_metrics"
ITEMSETS_FILE = OUTPUT_DIR / "frequent_itemsets.csv"
RULES_FILE = OUTPUT_DIR / "association_rules.csv"

MIN_SUPPORT = 0.01


def load_baskets():
    baskets = pd.read_csv(INPUT_FILE, dtype={"invoice": "string", "products": "string"})
    transactions = baskets["products"].str.split(",").tolist()
    print(f"Transactions loaded: {len(transactions):,}")
    return transactions


def encode_transactions(transactions):
    encoder = TransactionEncoder()
    encoded_array = encoder.fit(transactions).transform(transactions)
    basket_matrix = pd.DataFrame(encoded_array, columns=encoder.columns_)
    print(f"Unique products encoded: {basket_matrix.shape[1]:,}")
    return basket_matrix


def generate_frequent_itemsets(basket_matrix):
    print("\nRunning Apriori algorithm...")
    frequent_itemsets = apriori(
        basket_matrix,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        max_len=3,
        low_memory=True,
    )
    frequent_itemsets["itemsets"] = frequent_itemsets["itemsets"].apply(
        lambda items: ", ".join(sorted(items))
    )
    frequent_itemsets = frequent_itemsets.sort_values(by="support", ascending=False)
    return frequent_itemsets


def generate_association_rules(frequent_itemsets):
    print("\nGenerating association rules...")
    rules = association_rules(
        frequent_itemsets.assign(
            itemsets=frequent_itemsets["itemsets"].apply(
                lambda x: frozenset(x.split(", "))
            )
        ),
        metric="lift",
        min_threshold=1.0,
    )
    rules["antecedents"] = rules["antecedents"].apply(
        lambda x: ", ".join(sorted(x))
    )
    rules["consequents"] = rules["consequents"].apply(
        lambda x: ", ".join(sorted(x))
    )
    rules = rules.sort_values(by="lift", ascending=False)
    return rules


def main():
    print("=" * 60)
    print("RETAILSENSE - FREQUENT ITEMSET MINING & ASSOCIATION RULES")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transactions = load_baskets()
    basket_matrix = encode_transactions(transactions)

    frequent_itemsets = generate_frequent_itemsets(basket_matrix)
    frequent_itemsets.to_csv(ITEMSETS_FILE, index=False)

    print("\nFrequent itemset summary:")
    print(f"Total frequent itemsets: {len(frequent_itemsets):,}")
    print("\nTop 15 frequent itemsets:")
    print(frequent_itemsets.head(15).to_string(index=False))
    print(f"\nResults saved: {ITEMSETS_FILE}")

    rules = generate_association_rules(frequent_itemsets)
    rules.to_csv(RULES_FILE, index=False)

    print("\nAssociation rules summary:")
    print(f"Total association rules: {len(rules):,}")
    print("\nTop 15 association rules (by lift):")
    print(
        rules[["antecedents", "consequents", "support", "confidence", "lift"]]
        .head(15)
        .to_string(index=False)
    )
    print(f"\nResults saved: {RULES_FILE}")


if __name__ == "__main__":
    main()