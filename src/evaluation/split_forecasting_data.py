import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_features.csv"
)

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecast_train.csv"
)

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecast_test.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - CHRONOLOGICAL TRAIN TEST SPLIT")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    unique_dates = sorted(df["sales_date"].unique())

    split_index = int(len(unique_dates) * 0.80)

    split_date = unique_dates[split_index]

    train = df[df["sales_date"] < split_date].copy()

    test = df[df["sales_date"] >= split_date].copy()

    print("\nSplit date:", split_date)

    print("\nTraining dataset:")
    print("Rows:", len(train))
    print("Start:", train["sales_date"].min())
    print("End:", train["sales_date"].max())

    print("\nTesting dataset:")
    print("Rows:", len(test))
    print("Start:", test["sales_date"].min())
    print("End:", test["sales_date"].max())

    print("\nProduct distribution in training:")
    print(train.groupby("stockcode").size())

    print("\nProduct distribution in testing:")
    print(test.groupby("stockcode").size())

    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)

    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    print("\nTraining data saved:", TRAIN_FILE)
    print("Testing data saved:", TEST_FILE)

    print("\nChronological split completed.")


if __name__ == "__main__":
    main()