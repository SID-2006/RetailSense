
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_clv.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"


def load_clv():
    clv = pd.read_csv(INPUT_FILE)
    print(f"Customer profiles loaded: {len(clv):,}")
    return clv


def plot_revenue_distribution(clv):
    plt.figure(figsize=(10, 6))

    plt.hist(clv["total_revenue"], bins=50, edgecolor="black")

    plt.title("Customer Historical Revenue Distribution")
    plt.xlabel("Total Revenue (£)")
    plt.ylabel("Number of Customers")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "customer_clv_distribution.png", dpi=300)
    plt.close()


def plot_top_customers(clv):
    top_customers = clv.nlargest(15, "total_revenue")

    plt.figure(figsize=(11, 6))

    plt.bar(
        top_customers["customer_id"].astype(str),
        top_customers["total_revenue"],
        edgecolor="black"
    )

    plt.title("Top 15 Customers by Historical Revenue")
    plt.xlabel("Customer ID")
    plt.ylabel("Historical Revenue (£)")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "top_15_customers_clv.png", dpi=300)
    plt.close()


def plot_aov_distribution(clv):
    plt.figure(figsize=(10, 6))

    plt.hist(clv["average_order_value"], bins=50, edgecolor="black")

    plt.title("Average Order Value Distribution")
    plt.xlabel("Average Order Value (£)")
    plt.ylabel("Number of Customers")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "customer_aov_distribution.png", dpi=300)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clv = load_clv()

    plot_revenue_distribution(clv)
    plot_top_customers(clv)
    plot_aov_distribution(clv)

    print("\nAll CLV visualizations generated successfully.")


if __name__ == "__main__":
    main()
