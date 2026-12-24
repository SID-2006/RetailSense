
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "sales_transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "anomalies"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

OUTPUT_FILE = OUTPUT_DIR / "isolation_forest_anomalies.csv"
MODEL_FILE = MODEL_DIR / "isolation_forest.pkl"

CHUNK_SIZE = 10_000
TRAIN_SIZE = 20_000
RANDOM_STATE = 42

FEATURES = ["quantity", "price", "revenue"]


def transform_features(data):
    return np.log1p(data[FEATURES].to_numpy(dtype=np.float32))


def detect_anomalies():
    print("ISOLATION FOREST - FULL DATASET SCORING\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Pass 1: Build a reproducible training sample.
    print("Preparing training data...")

    training_chunks = []

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=CHUNK_SIZE,
        usecols=FEATURES,
        low_memory=False
    ):
        training_chunks.append(chunk)

    training_data = pd.concat(training_chunks, ignore_index=True)

    training_data = training_data.sample(
        n=TRAIN_SIZE,
        random_state=RANDOM_STATE
    )

    X_train = transform_features(training_data)

    del training_chunks, training_data

    # Pass 2: Train one fixed Isolation Forest.
    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=100,
        max_samples=256,
        contamination=0.01,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    model.fit(X_train)
    del X_train

    joblib.dump(model, MODEL_FILE)

    print("Model training completed.")
    print("Training rows:", TRAIN_SIZE)

    # Pass 3: Score every transaction using the same model.
    print("\nScoring the complete dataset...")

    total_rows = 0
    anomaly_count = 0
    first_chunk = True

    for chunk in pd.read_csv(
        DATA_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        features = transform_features(chunk)

        predictions = model.predict(features)
        scores = model.decision_function(features)

        chunk["anomaly_score"] = scores
        chunk["is_anomaly"] = predictions == -1

        anomalies = chunk.loc[chunk["is_anomaly"]].copy()

        if not anomalies.empty:
            anomalies.to_csv(
                OUTPUT_FILE,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False
            )

            first_chunk = False

        anomaly_count += len(anomalies)
        total_rows += len(chunk)

        print(
            f"Scored: {total_rows:,} | "
            f"Anomalies: {anomaly_count:,}"
        )

        del features, predictions, scores, anomalies, chunk

    print("\nISOLATION FOREST RESULTS")
    print("=" * 50)
    print("Training rows:", TRAIN_SIZE)
    print("Total rows scored:", total_rows)
    print("Anomalies detected:", anomaly_count)
    print(
        "Anomaly percentage:",
        round(anomaly_count / total_rows * 100, 2)
    )
    print("Model saved:", MODEL_FILE)
    print("Anomalies saved:", OUTPUT_FILE)


if __name__ == "__main__":
    detect_anomalies()
