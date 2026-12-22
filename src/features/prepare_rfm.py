
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_rfm.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "features" / "customer_rfm_scaled.csv"



def load_rfm():
    """Load the original customer RFM dataset."""

    rfm = pd.read_csv(INPUT_FILE)

    print(f"Customer profiles loaded: {len(rfm):,}")

    return rfm



def transform_rfm(rfm):
    """Apply log transformation to reduce feature skewness."""

    transformed = rfm.copy()

    transformed["recency"] = np.log1p(transformed["recency"])
    transformed["frequency"] = np.log1p(transformed["frequency"])
    transformed["monetary"] = np.log1p(transformed["monetary"])

    print("\nLog transformation completed.")

    return transformed



def scale_rfm(rfm):
    """Standardize transformed RFM features."""

    scaler = StandardScaler()

    features = ["recency", "frequency", "monetary"]

    scaled_values = scaler.fit_transform(rfm[features])

    scaled_rfm = pd.DataFrame(
        scaled_values,
        columns=features
    )

    # Preserve customer identification
    scaled_rfm.insert(0, "customer_id", rfm["customer_id"].values)

    print("\nStandardization completed.")

    return scaled_rfm



def main():
    """Prepare the final machine-learning RFM dataset."""

    print("=" * 55)
    print("RETAILSENSE - RFM FEATURE PREPARATION")
    print("=" * 55)

    rfm = load_rfm()

    transformed_rfm = transform_rfm(rfm)

    scaled_rfm = scale_rfm(transformed_rfm)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    scaled_rfm.to_csv(OUTPUT_FILE, index=False)

    print(f"\nML-ready dataset saved to: {OUTPUT_FILE}")
    print("\nSample scaled features:")
    print(scaled_rfm.head().to_string(index=False))


if __name__ == "__main__":
    main()
