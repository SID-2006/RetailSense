
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load forecasting predictions
predictions = pd.read_csv(
    "artifacts/model_metrics/improved_gradient_boosting_predictions.csv"
)

# Load identified demand spikes
spikes = pd.read_csv(
    "artifacts/model_metrics/potential_demand_spikes.csv"
)

# Convert dates
predictions["sales_date"] = pd.to_datetime(predictions["sales_date"])
spikes["sales_date"] = pd.to_datetime(spikes["sales_date"])

# Keep only actual spikes
spikes = spikes[spikes["spike"] == True]

# Match spikes with forecasting test observations
spike_data = predictions.merge(
    spikes[["sales_date", "stockcode", "spike_ratio"]],
    on=["sales_date", "stockcode"],
    how="inner"
)

output_dir = Path("artifacts/eda")
output_dir.mkdir(parents=True, exist_ok=True)

products = sorted(predictions["stockcode"].unique())

for product in products:

    product_df = predictions[
        predictions["stockcode"] == product
    ].sort_values("sales_date")

    product_spikes = spike_data[
        spike_data["stockcode"] == product
    ]

    plt.figure(figsize=(14, 5))

    # Actual demand
    plt.plot(
        product_df["sales_date"],
        product_df["actual_quantity"],
        label="Actual Demand",
        linewidth=1.8
    )

    # Predicted demand
    plt.plot(
        product_df["sales_date"],
        product_df["predicted_quantity"],
        label="Predicted Demand",
        linewidth=1.8,
        alpha=0.8
    )

    # Highlight actual demand spikes
    plt.scatter(
        product_spikes["sales_date"],
        product_spikes["quantity_sold"]
        if "quantity_sold" in product_spikes.columns
        else product_df.set_index("sales_date")
        .loc[product_spikes["sales_date"], "actual_quantity"].values,
        label="Actual Demand Spikes",
        marker="x",
        s=90
    )

    plt.title(f"Demand Forecasting with Spike Detection - Product {product}")
    plt.xlabel("Date")
    plt.ylabel("Quantity Sold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    file_path = output_dir / f"demand_spikes_{product}.png"
    plt.savefig(file_path, dpi=300)
    plt.close()

    print(f"Saved: {file_path}")

print("\nDemand spike visualizations completed.")
print(f"Test-period spikes visualized: {len(spike_data)}")
