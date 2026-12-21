
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"


def analyze_monthly_sales():
    print("Analyzing monthly sales trends...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    monthly_data = {}

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        chunk["invoicedate"] = pd.to_datetime(
    chunk["invoicedate"],
    format="%d-%m-%Y %H:%M"
)

        chunk["month"] = chunk["invoicedate"].dt.to_period("M")

        for month, group in chunk.groupby("month"):
            if month not in monthly_data:
                monthly_data[month] = {
                    "revenue": 0,
                    "quantity_sold": 0,
                    "invoices": set(),
                    "customers": set()
                }

            monthly_data[month]["revenue"] += group["revenue"].sum()
            monthly_data[month]["quantity_sold"] += group["quantity"].sum()

            monthly_data[month]["invoices"].update(
                group["invoice"].dropna().unique()
            )

            monthly_data[month]["customers"].update(
                group["customer_id"].dropna().unique()
            )

    results = []

    for month, values in monthly_data.items():
        results.append({
            "month": str(month),
            "revenue": values["revenue"],
            "quantity_sold": values["quantity_sold"],
            "invoices": len(values["invoices"]),
            "customers": len(values["customers"])
        })

    report = pd.DataFrame(results)

    report = report.sort_values("month")

    report["average_order_value"] = (
    report["revenue"] / report["invoices"]
    ).round(2)

    report["revenue"] = report["revenue"].round(2)

    output_file = OUTPUT_DIR / "monthly_sales_summary.csv"

    report.to_csv(output_file, index=False)

    print("MONTHLY SALES SUMMARY")
    print("=" * 75)
    print(report.to_string(index=False))

    print("\nBEST MONTH BY REVENUE")
    print("=" * 75)
    print(report.loc[report["revenue"].idxmax()].to_string())

    print("\nLOWEST MONTH BY REVENUE")
    print("=" * 75)
    print(report.loc[report["revenue"].idxmin()].to_string())

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    analyze_monthly_sales()
