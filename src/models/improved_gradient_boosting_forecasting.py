
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 60)
print("RETAILSENSE - IMPROVED GRADIENT BOOSTING FORECASTING")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

data_path = (
    BASE_DIR / "data" / "features"
    / "forecasting_trend_features.csv"
)

model_path = (
    BASE_DIR / "artifacts" / "models"
    / "improved_gradient_boosting_demand.pkl"
)

prediction_path = (
    BASE_DIR / "artifacts" / "model_metrics"
    / "improved_gradient_boosting_predictions.csv"
)

df = pd.read_csv(data_path)
df["sales_date"] = pd.to_datetime(df["sales_date"])

df = df.sort_values(["stockcode", "sales_date"]).copy()

# Create additional historical lag features
grouped = df.groupby("stockcode")["quantity_sold"]

df["lag_1"] = grouped.shift(1)
df["lag_7"] = grouped.shift(7)
df["lag_14"] = grouped.shift(14)

df["rolling_mean_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(14).mean()
)

# Remove rows without sufficient history
df = df.dropna().copy()

# Chronological split: same test period as previous experiments
split_date = pd.Timestamp("2011-07-25")

train_df = df[df["sales_date"] < split_date].copy()
test_df = df[df["sales_date"] >= split_date].copy()

# Feature selection
categorical_features = [
    "stockcode",
    "weekday",
    "month"
]

numerical_features = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_3",
    "rolling_mean_7",
    "rolling_mean_14",
    "demand_change_1",
    "demand_change_7",
    "demand_volatility"
]

feature_columns = categorical_features + numerical_features

X_train = train_df[feature_columns]
y_train = train_df["quantity_sold"]

X_test = test_df[feature_columns]
y_test = test_df["quantity_sold"]

# Encode categorical features correctly
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Build model pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42
            )
        )
    ]
)

print("\nTraining improved Gradient Boosting model...")

model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nModel evaluation:")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")

print("\nDataset split:")
print(f"Training rows: {len(train_df)}")
print(f"Testing rows:  {len(test_df)}")
print(f"Training dates: {train_df['sales_date'].min().date()} to {train_df['sales_date'].max().date()}")
print(f"Testing dates:  {test_df['sales_date'].min().date()} to {test_df['sales_date'].max().date()}")

# Save model
joblib.dump(model, model_path)
print("\nImproved model saved successfully.")

# Save predictions
prediction_df = pd.DataFrame({
    "sales_date": test_df["sales_date"].values,
    "stockcode": test_df["stockcode"].values,
    "actual_quantity": y_test.values,
    "predicted_quantity": predictions
})

prediction_df.to_csv(prediction_path, index=False)

print("Predictions saved successfully.")
print(f"Prediction file: {prediction_path}")

print("\nTraining and evaluation completed successfully.")
