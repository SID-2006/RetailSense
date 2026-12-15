
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "online+retail+ii"
    / "online_retail_II.xlsx"
)

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "retail_transactions.csv"


def load_retail_data():
    """Load both yearly sheets and combine them."""

    print("Reading Excel dataset...")

    sheets = pd.read_excel(
        RAW_FILE,
        sheet_name=None,
        engine="openpyxl"
    )

    print("Sheets found:", list(sheets.keys()))

    dataframes = []

    for sheet_name, df in sheets.items():
        print(f"Loaded {sheet_name}: {len(df):,} rows")
        dataframes.append(df)

    combined_df = pd.concat(dataframes, ignore_index=True)

    print("\nCombined dataset:")
    print("Shape:", combined_df.shape)

    return combined_df


def save_data(df):
    """Save combined transactions as CSV."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nDataset saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    retail_df = load_retail_data()
    save_data(retail_df)

    print("\nFirst five records:")
    print(retail_df.head())
