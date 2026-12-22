
import pandas as pd
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merchandise_sales.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_rfm.csv"

# RFM reference date
REFERENCE_DATE = pd.Timestamp("2011-12-10")


def load_transactions():
    """Load only the columns required for customer RFM analysis."""

    required_columns = [
        "invoice",
        "customer_id",
        "invoicedate",
        "revenue"
    ]

    transactions = pd.read_csv(
        INPUT_FILE,
        usecols=required_columns,
        dtype={"customer_id": "Int64"}
    )

    print(f"Transactions loaded: {len(transactions):,}")

    return transactions



def prepare_transactions(transactions):
    """Prepare valid transactions for customer-level analysis."""

    initial_rows = len(transactions)

    # Remove transactions without customer identification
    transactions = transactions.dropna(subset=["customer_id"]).copy()

    # Convert invoice dates into datetime format
    transactions["invoicedate"] = pd.to_datetime(
        transactions["invoicedate"],
        format="%d-%m-%Y %H:%M"
    )

    # Remove invalid or zero-value revenue records
    transactions = transactions[
        transactions["revenue"] > 0
    ].copy()

    print(f"Initial transactions: {initial_rows:,}")
    print(f"Customer transactions: {len(transactions):,}")
    print(f"Excluded transactions: {initial_rows - len(transactions):,}")
    print(f"Identified customers: {transactions['customer_id'].nunique():,}")

    return transactions



def calculate_rfm(transactions):
    """Calculate Recency, Frequency, and Monetary for each customer."""

    rfm = transactions.groupby("customer_id").agg(
        last_purchase=("invoicedate", "max"),
        frequency=("invoice", "nunique"),
        monetary=("revenue", "sum")
    ).reset_index()

    # Calculate recency in days
    rfm["recency"] = (
        REFERENCE_DATE - rfm["last_purchase"].dt.normalize()
    ).dt.days

    # Remove the intermediate date column
    rfm = rfm.drop(columns=["last_purchase"])

    # Arrange columns in a clear order
    rfm = rfm[
        ["customer_id", "recency", "frequency", "monetary"]
    ]

    print("\nRFM metrics calculated successfully.")
    print(f"Customer profiles: {len(rfm):,}")

    return rfm




def main():
    """Run the complete customer RFM feature-engineering pipeline."""

    print("=" * 55)
    print("RETAILSENSE - CUSTOMER RFM FEATURE ENGINEERING")
    print("=" * 55)

    transactions = load_transactions()

    transactions = prepare_transactions(transactions)

    rfm = calculate_rfm(transactions)

    # Create output directory if it doesn't exist
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save customer RFM features
    rfm.to_csv(OUTPUT_FILE, index=False)

    print(f"\nRFM dataset saved to: {OUTPUT_FILE}")
    print("\nSample customer profiles:")
    print(rfm.head().to_string(index=False))


if __name__ == "__main__":
    main()
