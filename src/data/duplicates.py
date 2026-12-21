
from pathlib import Path
from collections import Counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "data_quality"

CHUNK_SIZE = 100_000


def analyze_duplicates():
    print("Analyzing exact duplicate transactions...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    seen_rows = {}
    duplicates_by_invoice = Counter()

    total_rows = 0
    total_duplicate_occurrences = 0

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        total_rows += len(chunk)

        hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        )

        for position, row_hash in enumerate(hashes):
            row_hash = int(row_hash)

            row = tuple(chunk.iloc[position].astype(object))

            if row_hash not in seen_rows:
                seen_rows[row_hash] = [row]
                continue

            matching_row_found = False

            for previous_row in seen_rows[row_hash]:
                if row == previous_row:
                    matching_row_found = True
                    break

            if matching_row_found:
                invoice = chunk.iloc[position]["invoice"]

                duplicates_by_invoice[invoice] += 1
                total_duplicate_occurrences += 1
            else:
                seen_rows[row_hash].append(row)

        print(f"Processed {total_rows:,} rows...")

    total_unique_combinations = sum(
        len(rows) for rows in seen_rows.values()
    )

    duplicate_percentage = (
        total_duplicate_occurrences / total_rows * 100
        if total_rows else 0
    )

    # Overall summary
    summary = pd.DataFrame([{
        "total_rows": total_rows,
        "unique_transaction_combinations": total_unique_combinations,
        "duplicate_occurrences": total_duplicate_occurrences,
        "duplicate_percentage": round(duplicate_percentage, 2),
        "invoices_containing_duplicates": len(duplicates_by_invoice)
    }])

    summary_file = OUTPUT_DIR / "duplicate_summary.csv"
    summary.to_csv(summary_file, index=False)

    # Invoice-level report
    invoice_report = pd.DataFrame(
        duplicates_by_invoice.items(),
        columns=["invoice", "duplicate_count"]
    )

    invoice_report = invoice_report.sort_values(
        "duplicate_count",
        ascending=False
    )

    invoice_file = OUTPUT_DIR / "duplicate_invoices.csv"
    invoice_report.to_csv(invoice_file, index=False)

    # Terminal report
    print("\nEXACT DUPLICATE REPORT")
    print("=" * 55)

    print("Total transaction rows:", f"{total_rows:,}")
    print("Unique combinations:", f"{total_unique_combinations:,}")
    print("Duplicate occurrences:", f"{total_duplicate_occurrences:,}")
    print("Duplicate percentage:", f"{duplicate_percentage:.2f}%")
    print("Affected invoices:", f"{len(duplicates_by_invoice):,}")

    print("\nTOP 10 INVOICES")
    print("=" * 55)
    print(invoice_report.head(10).to_string(index=False))

    print("\nREPORTS SAVED")
    print("=" * 55)
    print(summary_file)
    print(invoice_file)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    analyze_duplicates()
