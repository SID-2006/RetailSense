import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_product_sales.csv"
)

CANDIDATE_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_product_candidates.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING CANDIDATE INSPECTION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])
    candidates = pd.read_csv(CANDIDATE_FILE)

    top_products = candidates.head(5)["stockcode"].tolist()

    selected = df[df["stockcode"].isin(top_products)].copy()

    print("\nObservation period:")
    print("Start:", df["sales_date"].min())
    print("End:", df["sales_date"].max())

    print("\nIndividual product timelines:")

    summary = (
        selected.groupby("stockcode")
        .agg(
            first_sale=("sales_date", "min"),
            last_sale=("sales_date", "max"),
            active_days=("sales_date", "nunique"),
            total_quantity=("quantity_sold", "sum"),
            average_quantity=("quantity_sold", "mean"),
            median_quantity=("quantity_sold", "median"),
            maximum_quantity=("quantity_sold", "max")
        )
        .reset_index()
    )

    print(summary.round(2).to_string(index=False))

    print("\nYearly quantity distribution:")

    selected["year"] = selected["sales_date"].dt.year

    yearly = (
        selected.groupby(["stockcode", "year"])
        .agg(
            active_days=("sales_date", "nunique"),
            total_quantity=("quantity_sold", "sum")
        )
        .reset_index()
    )

    print(yearly.to_string(index=False))

    print("\nCandidate inspection completed.")


if __name__ == "__main__":
    main()