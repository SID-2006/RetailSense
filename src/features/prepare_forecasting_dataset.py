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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_dataset.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING DATASET PREPARATION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])
    candidates = pd.read_csv(CANDIDATE_FILE)

    selected_products = candidates.head(5)["stockcode"].tolist()

    selected = df[
        df["stockcode"].isin(selected_products)
    ].copy()

    operating_dates = sorted(df["sales_date"].unique())

    calendar = pd.DataFrame({
        "sales_date": operating_dates
    })

    products = pd.DataFrame({
        "stockcode": selected_products
    })

    calendar["key"] = 1
    products["key"] = 1

    panel = calendar.merge(products, on="key").drop(
        columns="key"
    )

    panel = panel.merge(
        selected[["sales_date", "stockcode", "quantity_sold"]],
        on=["sales_date", "stockcode"],
        how="left"
    )

    panel["quantity_sold"] = (
        panel["quantity_sold"].fillna(0)
    )

    panel["quantity_sold"] = panel["quantity_sold"].astype(int)

    panel = panel.sort_values(
        ["stockcode", "sales_date"]
    ).reset_index(drop=True)

    panel["weekday"] = panel["sales_date"].dt.dayofweek
    panel["month"] = panel["sales_date"].dt.month
    panel["year"] = panel["sales_date"].dt.year

    print("\nSelected products:", len(selected_products))
    print("Retailer-active dates:", len(operating_dates))
    print("Expected panel rows:", len(selected_products) * len(operating_dates))
    print("Actual panel rows:", len(panel))

    print("\nDemand coverage by product:")

    coverage = (
        panel.groupby("stockcode")
        .agg(
            total_quantity=("quantity_sold", "sum"),
            active_demand_days=("quantity_sold", lambda x: (x > 0).sum()),
            zero_demand_days=("quantity_sold", lambda x: (x == 0).sum())
        )
    )

    print(coverage.to_string())

    print("\nSample records:")
    print(panel.head(10).to_string(index=False))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUTPUT_FILE, index=False)

    print(f"\nForecasting dataset saved to: {OUTPUT_FILE}")
    print("\nForecasting dataset preparation completed.")


if __name__ == "__main__":
    main()