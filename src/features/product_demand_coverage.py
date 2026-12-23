import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_product_sales.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "product_demand_coverage.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - PRODUCT DEMAND COVERAGE ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    product_summary = (
        df.groupby("stockcode")
        .agg(
            total_quantity=("quantity_sold", "sum"),
            total_revenue=("revenue", "sum"),
            active_days=("sales_date", "nunique"),
            daily_records=("sales_date", "count")
        )
        .reset_index()
    )

    product_summary = product_summary.sort_values(
        "total_quantity",
        ascending=False
    )

    print("\nTotal products:", len(product_summary))

    print("\nTop 20 products by total quantity:")
    print(
        product_summary.head(20).round(2).to_string(index=False)
    )

    print("\nProduct activity statistics:")
    print(
        product_summary["active_days"].describe().round(2)
    )

    print("\nProducts by active-day coverage:")

    coverage = pd.cut(
        product_summary["active_days"],
        bins=[0, 30, 90, 180, 365, float("inf")],
        labels=[
            "1-30 days",
            "31-90 days",
            "91-180 days",
            "181-365 days",
            "365+ days"
        ]
    )

    print(coverage.value_counts().sort_index())

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    product_summary.to_csv(OUTPUT_FILE, index=False)

    print(f"\nCoverage report saved to: {OUTPUT_FILE}")
    print("\nProduct demand coverage analysis completed.")


if __name__ == "__main__":
    main()