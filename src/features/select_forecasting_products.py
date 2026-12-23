import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "product_demand_coverage.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "forecasting_product_candidates.csv"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FORECASTING PRODUCT SELECTION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    eligible = df[
        df["active_days"] >= 365
    ].copy()

    eligible = eligible.sort_values(
        "total_quantity",
        ascending=False
    )

    print("\nProducts meeting the activity threshold:",
          len(eligible))

    print("\nTop 20 eligible forecasting candidates:")

    print(
        eligible.head(20).round(2).to_string(index=False)
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    eligible.to_csv(OUTPUT_FILE, index=False)

    print(f"\nEligible products saved to: {OUTPUT_FILE}")
    print("\nForecasting product selection completed.")


if __name__ == "__main__":
    main()