
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "features" / "forecasting_dataset.csv"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "anomalies"
    / "lof_anomalies.csv"
)

CONTAMINATION = 0.01
NEIGHBORS = 35


def main():
    print("=" * 60)
    print("RETAILSENSE - PRODUCT-LEVEL LOF DETECTION")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    print(f"\nTotal observations: {len(df):,}")

    # Create cyclical calendar features.
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    feature_columns = [
        "quantity_sold",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
    ]

    anomaly_results = []

    for stockcode, group in df.groupby("stockcode"):

        group = group.copy()

        features = group[feature_columns].copy()

        # Reduce the skew in demand.
        features["quantity_sold"] = np.log1p(
            features["quantity_sold"].clip(lower=0)
        )

        # Standardize features within each product.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(features)

        model = LocalOutlierFactor(
            n_neighbors=NEIGHBORS,
            contamination=CONTAMINATION,
        )

        predictions = model.fit_predict(X_scaled)

        group["lof_score"] = model.negative_outlier_factor_
        group["is_anomaly"] = predictions == -1

        anomaly_results.append(group)

    results = pd.concat(anomaly_results, ignore_index=True)

    anomalies = results[results["is_anomaly"]].copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    anomalies.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("PRODUCT-LEVEL LOF RESULTS")
    print("=" * 60)

    print(f"Observations processed: {len(results):,}")
    print(f"Products analyzed: {results.stockcode.nunique()}")
    print(f"Anomalies detected: {len(anomalies):,}")

    print(
        f"Detection rate: "
        f"{len(anomalies) / len(results) * 100:.2f}%"
    )

    print("\nAnomalies by product:")
    print(
        anomalies.groupby("stockcode")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )

    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
