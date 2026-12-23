
import pandas as pd
from pathlib import Path

print("=" * 60)
print("RETAILSENSE - DEMAND TREND FEATURE VALIDATION")
print("=" * 60)

BASE_DIR = Path(__file__).resolve().parents[2]

input_path = (
    BASE_DIR / "data" / "features"
    / "forecasting_trend_features.csv"
)

df = pd.read_csv(input_path)

checks = {}

# 1. Missing values
checks["No missing values"] = df.isnull().sum().sum() == 0

# 2. Duplicate product-date records
checks["No duplicate product-date pairs"] = (
    df.duplicated(["stockcode", "sales_date"]).sum() == 0
)

# 3. Expected product count
checks["Exactly 5 products"] = df["stockcode"].nunique() == 5

# 4. Expected observations per product
rows_per_product = df.groupby("stockcode").size()
checks["596 observations per product"] = (
    (rows_per_product == 596).all()
)

# 5. Non-negative rolling means
checks["Rolling means are non-negative"] = (
    (df["rolling_mean_3"] >= 0).all()
    and (df["rolling_mean_7"] >= 0).all()
)

# 6. Non-negative volatility
checks["Volatility is non-negative"] = (
    (df["demand_volatility"] >= 0).all()
)

# 7. Required feature columns
required_features = [
    "rolling_mean_3",
    "rolling_mean_7",
    "demand_change_1",
    "demand_change_7",
    "demand_volatility"
]

checks["All required features exist"] = (
    set(required_features).issubset(df.columns)
)

# Display validation results
print("\nValidation results:")

for check, passed in checks.items():
    status = "PASS" if passed else "FAIL"
    print(f"{check}: {status}")

# Display observations per product
print("\nObservations per product:")
print(rows_per_product.to_string())

print("\nTotal rows:", len(df))
print("Missing values:", df.isnull().sum().sum())
print(
    "Duplicate product-date pairs:",
    df.duplicated(["stockcode", "sales_date"]).sum()
)

if all(checks.values()):
    print("\nVALIDATION PASSED")
else:
    print("\nVALIDATION FAILED")
