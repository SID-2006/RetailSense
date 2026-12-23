import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PANEL_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_dataset.csv"
)

SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_product_sales.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING DATASET VALIDATION")
    print("=" * 60)

    panel = pd.read_csv(PANEL_FILE, parse_dates=["sales_date"])
    source = pd.read_csv(SOURCE_FILE, parse_dates=["sales_date"])

    checks = {}

    checks["No duplicate product-date pairs"] = (
        not panel.duplicated(["sales_date", "stockcode"]).any()
    )

    checks["No missing values"] = not panel.isnull().any().any()

    checks["No negative demand"] = (
        (panel["quantity_sold"] >= 0).all()
    )

    checks["Exactly 604 dates per product"] = (
        panel.groupby("stockcode")["sales_date"].nunique().eq(604).all()
    )

    panel_totals = panel.groupby("stockcode")["quantity_sold"].sum()

    source_totals = (
        source[source["stockcode"].isin(panel["stockcode"].unique())]
        .groupby("stockcode")["quantity_sold"]
        .sum()
    )

    checks["Product quantities reconcile"] = (
        panel_totals.sort_index().equals(source_totals.sort_index())
    )

    print("\nValidation results:")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")

    print("\nPanel shape:", panel.shape)
    print("Products:", panel["stockcode"].nunique())
    print("Unique dates:", panel["sales_date"].nunique())

    if all(checks.values()):
        print("\nOVERALL RESULT: PASS")
    else:
        print("\nOVERALL RESULT: FAIL")


if __name__ == "__main__":
    main()