# Local Outlier Factor (LOF) Analysis Report

## 1. Objective
Identify unusual product demand observations using Local Outlier Factor, a density-based unsupervised anomaly detection algorithm.

## 2. Dataset
- Source: forecasting_dataset.csv
- Total observations: 3,020
- Products analyzed: 5
- Observations per product: 604
- Sampling: No sampling; complete available dataset used.

## 3. Model Configuration
- Algorithm: Local Outlier Factor
- Neighbors: 35
- Contamination: 0.01
- Features:
  - Log-transformed quantity_sold
  - weekday_sin
  - weekday_cos
  - month_sin
  - month_cos
- Scaling: StandardScaler fitted separately for each product.
- Model fitted independently for each product.

## 4. Results
- Total observations processed: 3,020
- Anomalies detected: 35
- Detection rate: 1.16%
- Products analyzed: 5
- Anomalies per product: 7

## 5. Key Findings

### Unusually high demand
- Product 85123A: 3,114 units on 11 January 2011.
- Product 22197: 4,314 units on 27 May 2011.
- Product 84077: 6,528 units on 2 December 2010.
- Product 84077: 4,848 units on 27 October 2011.
- Product 84077: 4,575 units on 4 November 2010.

### Unusually low demand
- Product 85099B had seven flagged observations with zero sales.
- Product 21212 had several flagged observations with zero or very low sales.
- Product 22197 also had multiple zero-demand observations.

## 6. Improvements Made
The initial pooled LOF model mixed products with different demand scales.

The improved model:
- Fits a separate LOF model for each product.
- Uses log-transformed demand.
- Represents weekdays and months using cyclical sine and cosine features.
- Uses 35 nearest neighbors.
- Eliminates the duplicate-value numerical warnings observed in the initial version.

## 7. Limitations
- Only five selected products were analyzed.
- Contamination was configured at 1%; this is not a verified anomaly rate.
- Zero demand does not prove a stockout.
- No ground-truth anomaly labels are available.
- LOF identifies unusual local patterns, not confirmed business errors.

## 8. Conclusion
The product-level LOF model identified 35 unusual product-day observations across five products.

The findings include unusually high demand spikes and unusually low demand periods. These observations can help prioritize further investigation of retail demand patterns.

The results are exploratory and should not be interpreted as confirmed operational incidents.