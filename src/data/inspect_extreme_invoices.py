
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "ORIGINAL": PROJECT_ROOT / "data" / "processed" / "retail_transactions.csv",
    "CLEANED": PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
}

INVOICE_IDS = ["581483", "541431"]


def inspect_invoices():
    for name, file_path in FILES.items():
        print(f"\n{'=' * 65}")
        print(name, "DATASET")
        print("=" * 65)

        for invoice_id in INVOICE_IDS:
            matching_rows = []

            for chunk in pd.read_csv(
                file_path,
                chunksize=100_000,
                low_memory=False,
                dtype={"Invoice": str} if name == "ORIGINAL"
                else {"invoice": str}
            ):
                column = "Invoice" if name == "ORIGINAL" else "invoice"

                rows = chunk.loc[
                    chunk[column] == invoice_id
                ]

                if not rows.empty:
                    matching_rows.append(rows)

            print(f"\nINVOICE: {invoice_id}")
            print("-" * 65)

            if not matching_rows:
                print("Invoice not found.")
                continue

            invoice = pd.concat(
                matching_rows,
                ignore_index=True
            )

            print("Total rows:", len(invoice))

            print(invoice.to_string(index=False))


if __name__ == "__main__":
    inspect_invoices()
