import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_features.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING FEATURES VALIDATION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    checks = {}

    checks["No missing values"] = not df.isnull().any().any()

    checks["No negative demand"] = (
        (df["quantity_sold"] >= 0).all()
    )

    checks["No negative lag values"] = (
        (df[["lag_1", "lag_7", "lag_14"]] >= 0).all().all()
    )

    checks["Positive rolling standard deviations"] = (
        (df["rolling_std_7"] >= 0).all()
    )

    checks["No duplicate product-date pairs"] = (
        not df.duplicated(["stockcode", "sales_date"]).any()
    )

    checks["Correct row count"] = len(df) == 2950

    print("\nValidation results:")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    print("\nDataset shape:", df.shape)
    print("Products:", df["stockcode"].nunique())

    if all(checks.values()):
        print("\nOVERALL RESULT: PASS")
    else:
        print("\nOVERALL RESULT: FAIL")


if __name__ == "__main__":
    main()