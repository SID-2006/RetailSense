
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "retail_transactions.csv"
)


def investigate_transactions():
    negative_quantity = 0
    cancelled_invoice = 0
    both_conditions = 0
    zero_price = 0
    negative_price = 0

    samples = {
        "returns": [],
        "cancelled": [],
        "missing_description": [],
        "unmarked_returns": [],
        "negative_prices": []
    }

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=100_000,
        low_memory=False
    ):
        # Identify cancellations and negative quantities
        cancelled = (
            chunk["Invoice"]
            .astype(str)
            .str.startswith("C")
        )

        returned = chunk["Quantity"] < 0

        # Count transaction patterns
        negative_quantity += returned.sum()
        cancelled_invoice += cancelled.sum()
        both_conditions += (returned & cancelled).sum()

        # Count unusual prices
        zero_price += (chunk["Price"] == 0).sum()
        negative_price += (chunk["Price"] < 0).sum()

        # Collect sample negative quantities
        if len(samples["returns"]) < 5:
            rows = chunk.loc[returned]

            samples["returns"].extend(
                rows.head(
                    5 - len(samples["returns"])
                ).to_dict("records")
            )

        # Collect sample cancelled invoices
        if len(samples["cancelled"]) < 5:
            rows = chunk.loc[cancelled]

            samples["cancelled"].extend(
                rows.head(
                    5 - len(samples["cancelled"])
                ).to_dict("records")
            )

        # Collect missing descriptions
        if len(samples["missing_description"]) < 5:
            rows = chunk.loc[chunk["Description"].isna()]

            samples["missing_description"].extend(
                rows.head(
                    5 - len(samples["missing_description"])
                ).to_dict("records")
            )

        # Negative quantities not marked as cancellations
        if len(samples["unmarked_returns"]) < 10:
            rows = chunk.loc[
                returned & (~cancelled)
            ]

            samples["unmarked_returns"].extend(
                rows.head(
                    10 - len(samples["unmarked_returns"])
                ).to_dict("records")
            )

        # Negative prices
        if len(samples["negative_prices"]) < 10:
            rows = chunk.loc[chunk["Price"] < 0]

            samples["negative_prices"].extend(
                rows.head(
                    10 - len(samples["negative_prices"])
                ).to_dict("records")
            )

    # Print summary
    print("\nTRANSACTION INVESTIGATION")
    print("=" * 50)

    print("Negative quantity rows:", f"{negative_quantity:,}")
    print("Cancelled invoice rows:", f"{cancelled_invoice:,}")
    print("Rows having both conditions:", f"{both_conditions:,}")
    print("Zero-price rows:", f"{zero_price:,}")
    print("Negative-price rows:", f"{negative_price:,}")

    # Print collected examples
    for category, records in samples.items():
        print(f"\nSample: {category}")
        print("-" * 50)

        if records:
            print(
                pd.DataFrame(records).to_string(index=False)
            )
        else:
            print("No records found.")

    print("\nInvestigation completed.")


if __name__ == "__main__":
    investigate_transactions()
