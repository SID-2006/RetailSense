
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sales_transactions.csv"
)


def inspect_dataset():
    print("Loading cleaned sales dataset...")

    df = pd.read_csv(
        DATA_FILE,
        nrows=100_000,
        low_memory=False
    )

    print("\nDATASET STRUCTURE")
    print("=" * 50)

    print("Rows loaded:", f"{len(df):,}")
    print("Columns:", len(df.columns))

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nBasic statistics:")
    print(df.describe(include="all").T)

    print("\nMemory usage:")
    print(
        f"{df.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )


if __name__ == "__main__":
    inspect_dataset()
