
import pandas as pd
from pathlib import Path

print("=" * 60)
print("RETAILSENSE - DEMAND TREND FEATURE ENGINEERING")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

input_path = (
    BASE_DIR / "data" / "features"
    / "forecasting_dataset.csv"
)

output_path = (
    BASE_DIR / "data" / "features"
    / "forecasting_trend_features.csv"
)

df = pd.read_csv(input_path)

df["sales_date"] = pd.to_datetime(df["sales_date"])
df = df.sort_values(["stockcode", "sales_date"])

grouped = df.groupby("stockcode")["quantity_sold"]

# Previous demand
previous_demand = grouped.shift(1)

# Rolling demand averages (past observations only)
df["rolling_mean_3"] = grouped.transform(
    lambda x: x.shift(1).rolling(3).mean()
)

df["rolling_mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

# Demand changes
df["demand_change_1"] = (
    previous_demand - grouped.shift(2)
)

df["demand_change_7"] = (
    previous_demand - grouped.shift(8)
)

# Demand volatility
df["demand_volatility"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).std()
)

# Remove rows without sufficient historical observations
df = df.dropna().reset_index(drop=True)

# Save engineered dataset
df.to_csv(output_path, index=False)

print(f"\nRows generated: {len(df)}")
print(f"Products: {df['stockcode'].nunique()}")
print(f"Features generated:")
print(
    [
        "rolling_mean_3",
        "rolling_mean_7",
        "demand_change_1",
        "demand_change_7",
        "demand_volatility"
    ]
)

print("\nFeature statistics:")
print(
    df[
        [
            "rolling_mean_3",
            "rolling_mean_7",
            "demand_change_1",
            "demand_change_7",
            "demand_volatility"
        ]
    ].describe().round(2)
)

print(f"\nDataset saved to: {output_path}")
print("\nFeature engineering completed successfully.")
