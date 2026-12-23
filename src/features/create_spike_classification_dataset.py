
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Load forecasting dataset
# --------------------------------------------------

input_path = Path("data/features/forecasting_dataset.csv")
output_path = Path("data/features/spike_classification_dataset.csv")

df = pd.read_csv(input_path)

df["sales_date"] = pd.to_datetime(df["sales_date"])

df = df.sort_values(
    ["stockcode", "sales_date"]
).reset_index(drop=True)

print("Loaded forecasting dataset:", df.shape)

# --------------------------------------------------
# 2. Generate historical demand features
# --------------------------------------------------

grouped = df.groupby("stockcode")["quantity_sold"]

df["lag_1"] = grouped.shift(1)
df["lag_7"] = grouped.shift(7)
df["lag_14"] = grouped.shift(14)

df["rolling_mean_3"] = grouped.transform(
    lambda x: x.shift(1).rolling(3).mean()
)

df["rolling_mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

df["rolling_mean_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(14).mean()
)

df["demand_change_1"] = df["lag_1"] - grouped.shift(2)

df["demand_change_7"] = df["lag_1"] - grouped.shift(8)

df["demand_volatility"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).std()
)

# --------------------------------------------------
# 3. Define spike labels
# --------------------------------------------------

df["previous_7_mean"] = df["rolling_mean_7"]

df["is_spike"] = (
    (df["quantity_sold"] >= 500) &
    (df["quantity_sold"] >= 3 * df["previous_7_mean"])
).astype(int)

# --------------------------------------------------
# 4. Remove rows without sufficient history
# --------------------------------------------------

feature_columns = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_mean_14",
    "demand_change_1",
    "demand_change_7",
    "demand_volatility",
    "weekday",
    "month",
    "year"
]

required_columns = feature_columns + [
    "previous_7_mean",
    "is_spike"
]

df = df.dropna(subset=required_columns).copy()

# --------------------------------------------------
# 5. Validate dataset
# --------------------------------------------------

assert not df.duplicated(
    subset=["stockcode", "sales_date"]
).any()

assert df[required_columns].notna().all().all()

assert set(df["is_spike"].unique()).issubset({0, 1})

# --------------------------------------------------
# 6. Save dataset
# --------------------------------------------------

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

# --------------------------------------------------
# 7. Print summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("SPIKE CLASSIFICATION DATASET")
print("=" * 60)

print("Total observations:", len(df))
print("Unique products:", df["stockcode"].nunique())

print("\nClass distribution:")
print(df["is_spike"].value_counts().rename({
    0: "Normal Demand",
    1: "Demand Spike"
}))

print("\nSpike percentage:",
      round(df["is_spike"].mean() * 100, 2), "%")

split_date = pd.Timestamp("2011-07-25")

train = df[df["sales_date"] < split_date]
test = df[df["sales_date"] >= split_date]

print("\nChronological split:")
print("Training observations:", len(train))
print("Testing observations:", len(test))

print("\nTraining spike count:", train["is_spike"].sum())
print("Testing spike count:", test["is_spike"].sum())

print("\nDate range:",
      df["sales_date"].min(),
      "to",
      df["sales_date"].max())

print("\nSaved to:", output_path)
print("\nDataset validation: PASSED")
