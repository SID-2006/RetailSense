
import pandas as pd
from pathlib import Path

print("=" * 60)
print("RETAILSENSE - DEMAND SPIKE INVESTIGATION")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

data_path = (
    BASE_DIR / "data" / "features"
    / "forecasting_dataset.csv"
)

df = pd.read_csv(data_path)

df["sales_date"] = pd.to_datetime(df["sales_date"])
df = df.sort_values(["stockcode", "sales_date"])

# Calculate previous demand observations
df["previous_demand"] = df.groupby("stockcode")["quantity_sold"].shift(1)
df["previous_7_mean"] = (
    df.groupby("stockcode")["quantity_sold"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

df["spike_ratio"] = (
    df["quantity_sold"] / df["previous_7_mean"]
)

# Identify unusually high demand observations
df["spike"] = (
    (df["quantity_sold"] >= 500) &
    (df["spike_ratio"] >= 3)
)

spikes = df[df["spike"]].copy()

print(f"\nTotal observations: {len(df)}")
print(f"Potential demand spikes: {len(spikes)}")

print("\nPotential demand spikes by product:")

if not spikes.empty:
    print(
        spikes.groupby("stockcode")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nTop 20 potential demand spikes:")

    top_spikes = spikes.nlargest(20, "quantity_sold")[
        [
            "sales_date",
            "stockcode",
            "quantity_sold",
            "previous_demand",
            "previous_7_mean",
            "spike_ratio"
        ]
    ]

    print(top_spikes.round(2).to_string(index=False))
else:
    print("No observations met the spike criteria.")

# Save results
output_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "potential_demand_spikes.csv"
)

spikes.to_csv(output_path, index=False)

print(f"\nSpike analysis saved to: {output_path}")
print("\nInvestigation completed successfully.")
