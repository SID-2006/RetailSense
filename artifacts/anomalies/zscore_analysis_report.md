# Z-Score Anomaly Detection Report

## 1. Objective
Identify statistically unusual transaction quantities, unit prices and revenue values across the complete RetailSense transaction dataset.

## 2. Dataset
- Source: `sales_transactions.csv`
- Total transactions: 1,041,670
- Processing: Chunk-based, two-pass calculation
- Threshold: Absolute Z-score greater than 3

## 3. Global Statistics

| Feature | Mean | Standard Deviation |
|---|---:|---:|
| Quantity | 10.9635 | 126.5149 |
| Price | 4.0767 | 51.4477 |
| Revenue | 20.1336 | 203.1164 |

## 4. Detection Results

| Feature | Anomalies | Percentage |
|---|---:|---:|
| Quantity | 1,590 | 0.15% |
| Price | 1,046 | 0.10% |
| Revenue | 1,615 | 0.16% |

- Unique flagged transaction rows: 3,468
- Distinct invoices containing flagged rows: 2,090
- Rows flagged by multiple features: 783
- Overall flagged transaction percentage: 0.33%

## 5. Key Findings

### Unusually high demand
- Invoice 581483 contained 80,995 units of PAPER CRAFT LITTLE BIRDIE.
- Invoice 541431 contained 74,215 units of MEDIUM CERAMIC TOP STORAGE JAR.
- Invoice 501534 contained multiple large-volume paper-product orders.

These may represent genuine bulk purchasing rather than incorrect records.

### Unusual financial transactions
- Manual transaction: £25,111.09.
- Amazon fee: £13,541.33.
- Adjust bad debt: £11,062.06.

These records demonstrate that unusual financial transactions should be investigated using their business context.

## 6. Limitations
- Global Z-scores are sensitive to skewed distributions.
- Different products and transaction types are compared using shared statistical thresholds.
- Statistical anomalies do not necessarily indicate data-quality errors.
- The method does not consider temporal or product-specific demand patterns.

## 7. Conclusion
The full-data Z-score experiment successfully identified 3,468 unusual transaction rows. The results demonstrate the usefulness of statistical anomaly detection while highlighting the need for contextual and machine-learning-based methods.

Next, Isolation Forest and Local Outlier Factor will be evaluated for comparison.