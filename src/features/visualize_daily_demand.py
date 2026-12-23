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
    / "daily_demand_trend.png"
)


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["sales_date"])

    df = df.sort_values("sales_date")

    plt.figure(figsize=(15, 6))

    plt.plot(
        df["sales_date"],
        df["total_quantity"],
        label="Daily Demand",
        alpha=0.5
    )

    plt.plot(
        df["sales_date"],
        df["total_quantity"].rolling(7).mean(),
        label="7-Day Moving Average",
        linewidth=2
    )

    plt.title("RetailSense - Daily Demand Trend")
    plt.xlabel("Date")
    plt.ylabel("Quantity Sold")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=300)
    plt.close()

    print("Daily demand visualization generated.")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()