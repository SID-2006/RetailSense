
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

Z_SCORE_FILE = (
    PROJECT_ROOT / "artifacts" / "anomalies" / "zscore_anomalies.csv"
)

ISOLATION_FOREST_FILE = (
    PROJECT_ROOT / "artifacts" / "anomalies"
    / "isolation_forest_anomalies.csv"
)

LOF_FILE = (
    PROJECT_ROOT / "artifacts" / "anomalies" / "lof_anomalies.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "artifacts" / "anomalies"
    / "anomaly_method_comparison.csv"
)

REPORT_FILE = (
    PROJECT_ROOT / "artifacts" / "anomalies"
    / "anomaly_method_comparison_report.md"
)


def main():
    print("=" * 60)
    print("RETAILSENSE - ANOMALY METHOD COMPARISON")
    print("=" * 60)

    zscore = pd.read_csv(Z_SCORE_FILE)
    isolation_forest = pd.read_csv(ISOLATION_FOREST_FILE)
    lof = pd.read_csv(LOF_FILE)

    methods = pd.DataFrame([
        {
            "method": "Z-score",
            "detection_level": "Transaction",
            "dataset": "sales_transactions.csv",
            "observations": 1_041_670,
            "anomalies": len(zscore),
        },
        {
            "method": "Isolation Forest",
            "detection_level": "Transaction",
            "dataset": "sales_transactions.csv",
            "observations": 1_041_670,
            "anomalies": len(isolation_forest),
        },
        {
            "method": "Local Outlier Factor",
            "detection_level": "Product-day",
            "dataset": "forecasting_dataset.csv",
            "observations": 3_020,
            "anomalies": len(lof),
        },
    ])

    methods["detection_rate_percent"] = (
        methods["anomalies"] / methods["observations"] * 100
    )

    methods.to_csv(OUTPUT_FILE, index=False)

    print("\nMethod comparison:")
    print(methods.to_string(index=False))

    print("\nImportant interpretation:")
    print(
        "Z-score and Isolation Forest operate at transaction level."
    )
    print(
        "LOF operates at product-day level. "
        "Their counts and detection rates are not directly comparable."
    )

    report = """# Anomaly Detection Method Comparison

## 1. Objective
Compare three unsupervised anomaly detection approaches used in RetailSense.

## 2. Method Comparison

| Method | Detection level | Dataset | Observations | Anomalies |
|---|---|---|---:|---:|
"""

    for _, row in methods.iterrows():
        report += (
            f"| {row['method']} | {row['detection_level']} "
            f"| {row['dataset']} | {row['observations']:,} "
            f"| {row['anomalies']:,} |\n"
        )

    report += """
## 3. Method Characteristics

### Z-score
- Statistical threshold-based detection.
- Uses global mean and standard deviation.
- Flags observations with absolute Z-score greater than 3.
- Suitable for identifying extreme numerical deviations.
- Sensitive to skewed distributions and extreme values.

### Isolation Forest
- Unsupervised tree-based anomaly detection.
- Trained on 20,000 sampled transactions.
- Scored the complete transaction dataset.
- Uses log-transformed quantity, price and revenue.
- Detects unusual combinations of numerical features.

### Local Outlier Factor
- Density-based anomaly detection.
- Applied separately to five products.
- Processes all 3,020 available product-day observations.
- Uses demand and cyclical calendar features.
- Identifies observations that differ from their local neighbourhood.

## 4. Important Comparison Limitation

Z-score and Isolation Forest detect transaction-level anomalies,
while LOF detects product-day demand anomalies.

The datasets, observation units and feature spaces differ.
Therefore, anomaly counts and detection rates must not be
interpreted as a direct ranking of model performance.

No ground-truth anomaly labels are available, so precision,
recall and accuracy cannot be established.

## 5. Business Interpretation

- Z-score identifies extreme transaction values and quantities.
- Isolation Forest identifies unusual combinations of transaction features.
- LOF identifies unusual demand patterns for selected products.

Detected anomalies require investigation before any operational
decision or data removal.

## 6. Conclusion

The three methods provide complementary perspectives on unusual
retail behaviour. Statistical detection and transaction-level
machine learning support transaction investigation, while
product-level LOF supports demand monitoring.

No single method should be treated as universally superior.
"""

    REPORT_FILE.write_text(report, encoding="utf-8")

    print(f"\nComparison CSV saved: {OUTPUT_FILE}")
    print(f"Comparison report saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
