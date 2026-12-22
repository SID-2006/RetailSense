import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLV_FILE = PROJECT_ROOT / "data" / "features" / "customer_clv.csv"
SEGMENT_FILE = PROJECT_ROOT / "data" / "features" / "customer_segments.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_segment_value.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"


def analyze_segment_value():
    clv = pd.read_csv(CLV_FILE)
    segments = pd.read_csv(SEGMENT_FILE)

    combined = clv.merge(
        segments[["customer_id", "segment"]],
        on="customer_id",
        how="inner",
        validate="one_to_one",
    )

    profile = (
        combined.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            total_revenue=("total_revenue", "sum"),
            average_revenue=("total_revenue", "mean"),
            median_revenue=("total_revenue", "median"),
            average_orders=("total_orders", "mean"),
            median_orders=("total_orders", "median"),
            average_order_value=("average_order_value", "mean"),
        )
        .round(2)
    )

    profile["revenue_share_percent"] = (
        profile["total_revenue"] / combined["total_revenue"].sum() * 100
    ).round(2)

    profile = profile.sort_values("total_revenue", ascending=False)
    profile.to_csv(OUTPUT_FILE)

    print("\nCUSTOMER VALUE BY SEGMENT")
    print("=" * 90)
    print(profile.to_string())
    print(f"\nTotal customers analyzed: {len(combined):,}")
    print(f"Total revenue: £{combined['total_revenue'].sum():,.2f}")
    print(f"\nOutput saved to: {OUTPUT_FILE}")


def visualize_segment_value():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    profile = pd.read_csv(OUTPUT_FILE)
    profile = profile.sort_values("total_revenue", ascending=False)

    plt.figure(figsize=(11, 6))
    plt.bar(profile["segment"], profile["total_revenue"], edgecolor="black")
    plt.title("Total Revenue by Customer Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Total Revenue (£)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "segment_revenue_contribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(11, 6))
    plt.bar(profile["segment"], profile["revenue_share_percent"], edgecolor="black")
    plt.title("Revenue Share by Customer Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Revenue Share (%)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "segment_revenue_share.png", dpi=300)
    plt.close()

    print("Segment revenue visualizations generated successfully.")


if __name__ == "__main__":
    analyze_segment_value()
    visualize_segment_value()