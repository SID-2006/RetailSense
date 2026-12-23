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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "eda"
    / "monthly_demand_pattern.png"
)


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df["month"] = df["sales_date"].dt.month
    df["month_name"] = df["sales_date"].dt.month_name()

    monthly = (
        df.groupby(["month", "month_name"])["total_quantity"]
        .mean()
        .reset_index()
        .sort_values("month")
    )

    plt.figure(figsize=(13, 6))

    plt.bar(
        monthly["month_name"],
        monthly["total_quantity"]
    )

    plt.title("Average Daily Demand by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Daily Quantity Sold")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=300)
    plt.close()

    print("Monthly demand visualization generated.")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()