
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "processed" / "retail_transactions.csv"

INVOICE_ID = 538071 # Change this to the invoice you are investigating


def main():
    df = pd.read_csv(RAW_FILE, low_memory=False)

    invoice = df.loc[
        pd.to_numeric(df["Invoice"], errors="coerce") == INVOICE_ID
    ].copy()

    print("INVOICE:", INVOICE_ID)
    print("=" * 60)

    print("\nRows excluded by cleaning rules:")

    cancelled = invoice["Invoice"].astype(str).str.startswith("C")
    invalid_quantity = pd.to_numeric(
        invoice["Quantity"], errors="coerce"
    ) <= 0
    invalid_price = pd.to_numeric(
        invoice["Price"], errors="coerce"
    ) <= 0

    excluded = invoice.loc[
        cancelled | invalid_quantity | invalid_price
    ]

    if excluded.empty:
        print("No rows match the cleaning exclusion rules.")
    else:
        print(excluded.to_string(index=False))

    print("\nEXCLUSION SUMMARY")
    print("=" * 60)
    print("Cancelled invoice rows:", int(cancelled.sum()))
    print("Non-positive quantity rows:", int(invalid_quantity.sum()))
    print("Non-positive price rows:", int(invalid_price.sum()))
    print("Total excluded rows:", len(excluded))


if __name__ == "__main__":
    main()
