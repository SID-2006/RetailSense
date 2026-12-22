import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "features" / "cohort_retention.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "business_analysis"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    retention = pd.read_csv(
        INPUT_FILE,
        index_col=0
    )

    retention.index = retention.index.astype(str)

    plt.figure(figsize=(18, 10))

    sns.heatmap(
        retention,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        mask=retention.isna(),
        cbar_kws={"label": "Customer Retention (%)"}
    )

    plt.title("Customer Cohort Retention Analysis", fontsize=16)
    plt.xlabel("Months Since First Purchase")
    plt.ylabel("Customer Acquisition Cohort")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "cohort_retention_heatmap.png"

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Retention heatmap saved: {output_file}")

if __name__ == "__main__":
    main()