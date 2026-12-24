
# RetailSense — Anomaly Detection Analysis Report

## 1. Objective

The objective of this analysis is to identify unusual retail behaviour, including:
- Abnormally high or low transaction quantities.
- Unusual transaction prices and revenue.
- Unexpected product-level demand patterns.
- Potential operational or data-quality issues.

Three unsupervised anomaly detection approaches were explored: Z-score, Isolation Forest and Local Outlier Factor (LOF).

## 2. Dataset Overview

### Transaction-level analysis
- Dataset: `sales_transactions.csv`
- Total observations: 1,041,670
- Contains cleaned retail transaction records.

### Product-day analysis
- Dataset: `forecasting_dataset.csv`
- Total observations: 3,020
- Covers five selected products across 604 retailer-active dates.
- Zero demand was retained for retailer-active dates.

## 3. Z-score Detection

A statistical Z-score approach was applied to quantity, price and revenue.

- Threshold: absolute Z-score greater than 3.
- Processing: two-pass chunk-based analysis.
- All 1,041,670 transaction rows were evaluated.

### Results

| Feature | Anomalies |
|---|---:|
| Quantity | 1,590 |
| Price | 1,046 |
| Revenue | 1,615 |
| Unique flagged transactions | 3,468 |

Some extreme quantities represented genuine bulk orders rather than incorrect data.

The method is sensitive to skewed distributions and extreme values.

## 4. Isolation Forest Detection

Isolation Forest was used to identify unusual combinations of transaction features.

Configuration:
- Training sample: 20,000 transactions.
- Random state: 42.
- Estimators: 100.
- Contamination: 0.01.
- Features: log-transformed quantity, price and revenue.
- Full dataset scored in chunks of 10,000 rows.

### Results

- Total transactions scored: 1,041,670.
- Flagged transactions: 10,443.
- Detection rate: approximately 1.00%.

The model identified unusual transaction combinations, including bulk purchases and high-value transactions.

The model was trained on a sample but scored the complete transaction dataset.

## 5. Local Outlier Factor

LOF was applied separately to five selected products using product-day demand observations.

Features:
- Log-transformed quantity sold.
- Cyclical weekday features.
- Cyclical month features.

Configuration:
- Neighbours: 35.
- Contamination: 0.01.
- Scaling: StandardScaler separately for each product.

### Results

- Total observations: 3,020.
- Flagged observations: 35.
- Detection rate: approximately 1.16%.
- Seven anomalies detected for each selected product.

The method identified both unusually high and unusually low demand observations.

This analysis covers five selected products, not the entire product catalogue.

## 6. Method Comparison

| Method | Detection level | Observations | Anomalies |
|---|---|---:|---:|
| Z-score | Transaction | 1,041,670 | 3,468 |
| Isolation Forest | Transaction | 1,041,670 | 10,443 |
| LOF | Product-day | 3,020 | 35 |

The counts and detection rates are not directly comparable because the methods operate on different observation units and feature spaces.

No ground-truth anomaly labels are available. Therefore, precision, recall and accuracy cannot be established.

## 7. Business Findings

### Unusual transaction activity

Several extreme transactions were identified, including:
- Large bulk purchases.
- High-value product transactions.
- Unusual combinations of quantity and price.

For example, invoice 581483 contained a bulk purchase of PAPER CRAFT LITTLE BIRDIE with a quantity of 80,995.

Such observations should be investigated, not automatically removed.

### Operational records

Some flagged records involved non-merchandise codes such as:
- DOTCOM POSTAGE.
- POSTAGE.
- Manual adjustments.
- Other operational entries.

This demonstrates that unusual transaction values can reflect operational activity rather than suspicious customer behaviour.

### Product demand patterns

LOF identified unusual demand observations across the five selected products.

Both high-demand and low-demand observations were flagged. Zero demand on a retailer-active date does not establish a stockout; it may have other explanations.

## 8. Visualizations

Generated visualizations are stored in `artifacts/anomalies/visualizations/`.

- `transaction_anomaly_comparison.png`
- `isolation_forest_score_distribution.png`
- `lof_demand_anomaly_timeline.png`

## 9. Limitations

- No labelled anomaly dataset is available for supervised evaluation.
- Z-score assumes global numerical statistics and is sensitive to skewness.
- Isolation Forest was trained on a 20,000-row sample, although all transactions were scored.
- LOF covers only five selected products.
- Contamination settings influence the number of observations flagged.
- Detected anomalies may represent genuine business activity.
- Historical observations do not establish current retail behaviour.

## 10. Conclusion

The three approaches provide complementary views of unusual retail behaviour.

- Z-score identifies extreme numerical deviations.
- Isolation Forest identifies unusual combinations of transaction features.
- LOF identifies unusual local product-demand patterns.

The results can support transaction investigation and demand monitoring. However, anomaly flags should be treated as investigation signals rather than proof of fraud, errors or stockouts.

A retailer should combine model outputs with business context before taking operational action.

## 11. Day 8 Deliverables

- Z-score detection pipeline.
- Isolation Forest detection pipeline and saved model.
- LOF product-demand detection pipeline.
- Detected anomaly datasets.
- Anomaly method comparison.
- Anomaly visualizations.
- Consolidated anomaly analysis report.
