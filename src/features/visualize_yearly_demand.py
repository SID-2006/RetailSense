import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "daily_total_demand.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def main():

    print("=" * 60)
    print("RETAILSENSE - YEARLY DEMAND VISUALIZATION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df["year"] = df["sales_date"].dt.year
    df["month"] = df["sales_date"].dt.month

    monthly = (
        df[df["year"].isin([2010, 2011])]
        .groupby(["year", "month"])
        .agg(
            average_daily_demand=("total_quantity", "mean")
        )
        .reset_index()
    )

    pivot = monthly.pivot(
        index="month",
        columns="year",
        values="average_daily_demand"
    )

    pivot.plot(
        kind="line",
        marker="o",
        figsize=(12, 6)
    )

    plt.title("Monthly Average Daily Demand: 2010 vs 2011")
    plt.xlabel("Month")
    plt.ylabel("Average Daily Quantity Sold")
    plt.xticks(range(1, 13))
    plt.grid(True, alpha=0.3)
    plt.legend(title="Year")
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "yearly_demand_comparison.png"

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"\nChart saved to: {output_file}")
    print("\nYearly demand visualization completed.")


if __name__ == "__main__":
    main()