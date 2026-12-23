
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load improved forecasting predictions
df = pd.read_csv(
    "artifacts/model_metrics/improved_gradient_boosting_predictions.csv"
)

df["sales_date"] = pd.to_datetime(df["sales_date"])

output_dir = Path("artifacts/eda")
output_dir.mkdir(parents=True, exist_ok=True)

# Plot actual vs predicted demand for each product
products = sorted(df["stockcode"].unique())

for product in products:
    product_df = df[df["stockcode"] == product].sort_values("sales_date")

    plt.figure(figsize=(14, 5))

    plt.plot(
        product_df["sales_date"],
        product_df["actual_quantity"],
        label="Actual Demand",
        linewidth=2
    )

    plt.plot(
        product_df["sales_date"],
        product_df["predicted_quantity"],
        label="Predicted Demand",
        linewidth=2,
        alpha=0.8
    )

    plt.title(f"Actual vs Predicted Demand - Product {product}")
    plt.xlabel("Date")
    plt.ylabel("Quantity Sold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    file_path = output_dir / f"actual_vs_predicted_{product}.png"
    plt.savefig(file_path, dpi=300)
    plt.close()

    print(f"Saved: {file_path}")

print("\nActual vs predicted visualizations completed.")
