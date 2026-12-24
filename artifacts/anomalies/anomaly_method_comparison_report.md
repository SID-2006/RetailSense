# Anomaly Detection Method Comparison

## 1. Objective
Compare three unsupervised anomaly detection approaches used in RetailSense.

## 2. Method Comparison

| Method | Detection level | Dataset | Observations | Anomalies |
|---|---|---|---:|---:|
| Z-score | Transaction | sales_transactions.csv | 1,041,670 | 3,468 |
| Isolation Forest | Transaction | sales_transactions.csv | 1,041,670 | 10,443 |
| Local Outlier Factor | Product-day | forecasting_dataset.csv | 3,020 | 35 |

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
