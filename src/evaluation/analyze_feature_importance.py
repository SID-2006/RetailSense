import joblib
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT / "artifacts" / "models" / "random_forest_demand.pkl"
)


def main():

    print("=" * 60)
    print("RETAILSENSE - FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)

    model = joblib.load(MODEL_FILE)

    features = [
        "stockcode",
        "weekday",
        "month",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_std_7"
    ]

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="importance",
        ascending=False
    )

    print("\nFeature importance ranking:")
    print(importance.round(4).to_string(index=False))

    print("\nFeature importance analysis completed.")


if __name__ == "__main__":
    main()