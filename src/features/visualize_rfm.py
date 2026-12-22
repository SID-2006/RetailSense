
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_rfm.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"



def load_rfm():
    """Load the customer RFM dataset."""

    rfm = pd.read_csv(INPUT_FILE)

    print(f"Customer profiles loaded: {len(rfm):,}")

    return rfm


def plot_recency(rfm):
    """Visualize the distribution of customer recency."""

    plt.figure(figsize=(10, 6))

    plt.hist(
        rfm["recency"],
        bins=40,
        edgecolor="black"
    )

    plt.title("Customer Recency Distribution")
    plt.xlabel("Days Since Last Purchase")
    plt.ylabel("Number of Customers")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_recency_distribution.png", dpi=300)
    plt.close()

    print("Recency distribution chart saved.")



def plot_frequency(rfm):
    """Visualize the distribution of customer purchase frequency."""

    plt.figure(figsize=(10, 6))

    plt.hist(
        rfm["frequency"],
        bins=40,
        edgecolor="black"
    )

    plt.title("Customer Purchase Frequency Distribution")
    plt.xlabel("Number of Distinct Invoices")
    plt.ylabel("Number of Customers")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_frequency_distribution.png", dpi=300)
    plt.close()

    print("Frequency distribution chart saved.")





def plot_monetary(rfm):
    """Visualize the distribution of customer spending."""

    plt.figure(figsize=(10, 6))

    plt.hist(
        rfm["monetary"],
        bins=40,
        edgecolor="black"
    )

    plt.title("Customer Monetary Value Distribution")
    plt.xlabel("Total Customer Spending (£)")
    plt.ylabel("Number of Customers")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_monetary_distribution.png", dpi=300)
    plt.close()

    print("Monetary distribution chart saved.")



def main():
    """Generate all RFM distribution visualizations."""

    print("=" * 55)
    print("RETAILSENSE - RFM VISUALIZATION")
    print("=" * 55)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rfm = load_rfm()

    plot_recency(rfm)
    plot_frequency(rfm)
    plot_monetary(rfm)

    print("\nAll RFM visualizations generated successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
