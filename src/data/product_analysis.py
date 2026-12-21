
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"


def analyze_products():
    print("Analyzing product-level sales...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    product_data = {}

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        for stockcode, group in chunk.groupby("stockcode"):
            if stockcode not in product_data:
                product_data[stockcode] = {
                    "description": group["description"].dropna().iloc[0]
                    if group["description"].notna().any()
                    else "Unknown",
                    "revenue": 0,
                    "quantity_sold": 0,
                    "invoices": set(),
                    "customers": set()
                }

            product_data[stockcode]["revenue"] += group["revenue"].sum()
            product_data[stockcode]["quantity_sold"] += group["quantity"].sum()

            product_data[stockcode]["invoices"].update(
                group["invoice"].dropna().unique()
            )

            product_data[stockcode]["customers"].update(
                group["customer_id"].dropna().unique()
            )

        print(f"Processed {len(product_data):,} unique products...")

    results = []

    for stockcode, values in product_data.items():
        results.append({
            "stockcode": stockcode,
            "description": values["description"],
            "revenue": values["revenue"],
            "quantity_sold": values["quantity_sold"],
            "invoices": len(values["invoices"]),
            "customers": len(values["customers"])
        })

    report = pd.DataFrame(results)

    report["revenue"] = report["revenue"].round(2)

    report = report.sort_values(
        "revenue",
        ascending=False
    )

    output_file = OUTPUT_DIR / "product_sales_summary.csv"

    report.to_csv(output_file, index=False)

    print("\nTOP 15 PRODUCTS BY REVENUE")
    print("=" * 100)
    print(
        report.head(15).to_string(index=False)
    )

    print("\nTOP 15 PRODUCTS BY QUANTITY SOLD")
    print("=" * 100)

    quantity_report = report.sort_values(
        "quantity_sold",
        ascending=False
    )

    print(
        quantity_report.head(15).to_string(index=False)
    )

    print("\nPRODUCT SUMMARY")
    print("=" * 100)
    print("Unique products:", len(report))
    print("Total product revenue:", report["revenue"].sum())
    print("Total quantity sold:", report["quantity_sold"].sum())

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    analyze_products()
