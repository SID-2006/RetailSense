# Isolation Forest Anomaly Detection Report

## 1. Objective
Identify unusual transaction patterns using an unsupervised machine learning algorithm.

## 2. Dataset
- Source: sales_transactions.csv
- Total transactions scored: 1,041,670
- Training observations: 20,000
- Scoring strategy: Full dataset, processed in chunks.

## 3. Model Configuration
- Algorithm: Isolation Forest
- Estimators: 100
- Maximum samples per tree: 256
- Contamination: 0.01
- Random state: 42
- Features: Log-transformed quantity, price and revenue
- Parallel jobs: 1

## 4. Results
- Transactions scored: 1,041,670
- Anomalies detected: 10,443
- Detection percentage: 1.00%
- Distinct invoices affected: 5,174
- Distinct products affected: 1,766

## 5. Key Findings

### Bulk purchasing
- Invoice 497946 contained 19,152 units of BLACK AND WHITE PAISLEY FLOWER MUG.
- Invoice 495194 contained multiple large-volume product orders.
- Invoice 501534 contained 12,960 units of SET/6 STRAWBERRY PAPER CUPS.

### Unusual prices
- Invoice 556444 contained 60 PICNIC BASKET WICKER 60 PIECES at £649.50 each.
- Invoice 526934 contained 200 MIRROR, ARCHED GEORGIAN units at £19.42 each.

### Operational transactions
The model flagged non-merchandise product codes:
- DOT: 1,185 rows
- C2: 267 rows
- M: 264 rows
- POST: 154 rows

These records require business-context investigation.

## 6. Limitations
- The model was trained on a random subset of 20,000 transactions.
- The trained model scored all 1,041,670 transactions.
- Contamination is a configuration assumption, not a verified anomaly rate.
- Numerical features do not include product, customer or temporal context.
- Detected anomalies are not automatically data-quality errors.

## 7. Conclusion
Isolation Forest identified 10,443 unusual transaction records across the complete dataset. It detected combinations of quantities, prices and revenue that merit investigation.

The results will be compared with Z-score and Local Outlier Factor detection.