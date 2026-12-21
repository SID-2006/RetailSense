
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"


def inspect_special_products():
    print("Inspecting unusual stock codes...\n")

    special_codes = [
        "M",
        "DOT",
        "POST",
        "AMAZONFEE",
        "B",
        "ADJUST",
        "CRUK"
    ]

    data = []

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        filtered = chunk[
            chunk["stockcode"].astype(str).isin(special_codes)
        ]

        if not filtered.empty:
            data.append(
                filtered[
                    [
                        "stockcode",
                        "description",
                        "quantity",
                        "price",
                        "revenue"
                    ]
                ]
            )

    if not data:
        print("No matching stock codes found.")
        return

    result = pd.concat(data, ignore_index=True)

    summary = (
        result.groupby(["stockcode", "description"], dropna=False)
        .agg(
            transaction_lines=("quantity", "size"),
            total_quantity=("quantity", "sum"),
            total_revenue=("revenue", "sum"),
            average_price=("price", "mean")
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )

    print(summary.to_string(index=False))


if __name__ == "__main__":
    inspect_special_products()
