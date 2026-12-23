
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "merchandise_sales.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "features"
OUTPUT_FILE = OUTPUT_DIR / "market_basket.csv"


def load_transactions():
    transactions = pd.read_csv(
        INPUT_FILE,
        usecols=["invoice", "stockcode", "quantity"],
        dtype={
            "invoice": "string",
            "stockcode": "string"
        }
    )

    print(f"Transaction lines loaded: {len(transactions):,}")

    return transactions


def prepare_baskets(transactions):
    # Exclude invalid quantities
    transactions = transactions[
        transactions["quantity"] > 0
    ].copy()

    # One product should appear only once per invoice
    transactions = transactions.drop_duplicates(
        subset=["invoice", "stockcode"]
    )

    # Convert invoice-product records into basket rows
    baskets = (
        transactions.groupby("invoice")["stockcode"]
        .apply(lambda products: ",".join(sorted(products.unique())))
        .reset_index()
    )

    baskets.rename(
        columns={"stockcode": "products"},
        inplace=True
    )

    baskets["basket_size"] = baskets["products"].str.count(",") + 1

    return baskets


def main():
    print("=" * 60)
    print("RETAILSENSE - MARKET BASKET PREPARATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transactions = load_transactions()
    baskets = prepare_baskets(transactions)

    baskets.to_csv(OUTPUT_FILE, index=False)

    print("\nBasket summary:")
    print(f"Unique baskets: {len(baskets):,}")
    print(f"Unique products: {transactions['stockcode'].nunique():,}")
    print(f"Average basket size: {baskets['basket_size'].mean():.2f}")
    print(f"Median basket size: {baskets['basket_size'].median():.0f}")
    print(f"Maximum basket size: {baskets['basket_size'].max()}")

    print(f"\nBasket dataset saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
