
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "business_analysis"
    / "monthly_sales_summary.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def visualize_monthly_sales():
    print("Creating monthly revenue visualization...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    df["month"] = pd.to_datetime(df["month"])

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=df,
        x="month",
        y="revenue",
        marker="o",
        linewidth=2
    )

    plt.title(
        "Monthly Revenue Trends (2009–2011)",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Month")
    plt.ylabel("Revenue (£)")

    plt.xticks(rotation=45)

    plt.tight_layout()

    output_file = OUTPUT_DIR / "monthly_revenue_trend.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")

    plt.show()

    print("\nVisualization saved:", output_file)


if __name__ == "__main__":
    visualize_monthly_sales()
