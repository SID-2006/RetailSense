
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "data_quality"


def analyze_countries():
    print("Analyzing sales by country...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    country_data = {}

    total_revenue = 0

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        total_revenue += chunk["revenue"].sum()

        grouped = chunk.groupby("country").agg(
            revenue=("revenue", "sum"),
            invoices=("invoice", "nunique"),
            customers=("customer_id", "nunique")
        )

        for country, row in grouped.iterrows():
            if country not in country_data:
                country_data[country] = {
                    "revenue": 0,
                    "invoices": set(),
                    "customers": set()
                }

            country_data[country]["revenue"] += row["revenue"]

        # Collect unique invoice and customer IDs across chunks.
        for country, group in chunk.groupby("country"):
            country_data[country]["invoices"].update(
                group["invoice"].dropna().unique()
            )

            country_data[country]["customers"].update(
                group["customer_id"].dropna().unique()
            )

        print(f"Processed {sum(len(v['invoices']) for v in country_data.values()):,} unique invoice-country pairs...")

    results = []

    for country, values in country_data.items():
        results.append({
            "country": country,
            "revenue": values["revenue"],
            "invoices": len(values["invoices"]),
            "customers": len(values["customers"])
        })

    report = pd.DataFrame(results)

    report["revenue_percentage"] = (
        report["revenue"] / total_revenue * 100
    ).round(2)

    report = report.sort_values(
        "revenue",
        ascending=False
    )

    output_file = OUTPUT_DIR / "country_sales_summary.csv"

    report.to_csv(output_file, index=False)

    print("\nCOUNTRY SALES SUMMARY")
    print("=" * 65)
    print("Total revenue:", round(total_revenue, 2))
    print("Countries:", len(report))

    print("\nTOP 15 COUNTRIES BY REVENUE")
    print("=" * 65)
    print(report.head(15).to_string(index=False))

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    analyze_countries()
