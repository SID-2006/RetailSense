
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "anomalies"
OUTPUT_FILE = OUTPUT_DIR / "zscore_anomalies.csv"

CHUNK_SIZE = 50_000
THRESHOLD = 3

COLUMNS = ["quantity", "price", "revenue"]


def detect_anomalies():
    print("FULL DATASET Z-SCORE DETECTION\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pass 1: Calculate count, mean and variance.
    count = 0
    sums = np.zeros(len(COLUMNS), dtype=np.float64)
    squared_sums = np.zeros(len(COLUMNS), dtype=np.float64)

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=CHUNK_SIZE,
        usecols=COLUMNS,
        low_memory=False
    ):
        values = chunk[COLUMNS].to_numpy(dtype=np.float64)

        count += len(values)
        sums += values.sum(axis=0)
        squared_sums += np.square(values).sum(axis=0)

        print(f"Statistics processed: {count:,} rows")

    means = sums / count
    variances = (squared_sums / count) - np.square(means)
    stds = np.sqrt(np.maximum(variances, 0))

    print("\nGLOBAL STATISTICS")
    for column, mean, std in zip(COLUMNS, means, stds):
        print(f"{column}: mean={mean:.4f}, std={std:.4f}")

    # Pass 2: Detect anomalies.
    anomaly_counts = np.zeros(len(COLUMNS), dtype=np.int64)
    total_rows = 0
    first_chunk = True

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        values = chunk[COLUMNS].to_numpy(dtype=np.float64)

        z_scores = np.zeros_like(values)
        valid_std = stds > 0

        z_scores[:, valid_std] = (
            values[:, valid_std] - means[valid_std]
        ) / stds[valid_std]

        masks = np.abs(z_scores) > THRESHOLD

        for i, column in enumerate(COLUMNS):
            chunk[f"{column}_zscore"] = z_scores[:, i]
            chunk[f"{column}_anomaly"] = masks[:, i]
            anomaly_counts[i] += masks[:, i].sum()

        combined_mask = masks.any(axis=1)
        anomalies = chunk.loc[combined_mask].copy()

        anomalies.to_csv(
            OUTPUT_FILE,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        if len(anomalies):
            first_chunk = False

        total_rows += len(chunk)
        print(f"Detection processed: {total_rows:,} rows")

    print("\nZ-SCORE RESULTS")
    print("=" * 50)

    for column, count_anomalies in zip(COLUMNS, anomaly_counts):
        print(
            f"{column}: {count_anomalies:,} "
            f"({count_anomalies / count * 100:.2f}%)"
        )

    print("Total unique flagged rows:", "See output file")
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    detect_anomalies()
