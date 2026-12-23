
# RetailSense - Demand Forecasting Model Comparison

## 1. Objective

Compare four forecasting approaches across five selected retail products.

## 2. Models Evaluated

1. Naive Lag-1 Baseline
2. Seasonal Lag-7 Baseline
3. Random Forest Regressor
4. Hist Gradient Boosting Regressor

## 3. Overall Results

| Model | Average MAE | Average RMSE |
|---|---:|---:|
| Lag-1 Baseline | 194.70 | 410.25 |
| Lag-7 Baseline | 189.97 | 393.76 |
| Random Forest | 189.35 | 337.43 |
| Hist Gradient Boosting | 185.15 | 322.58 |

Hist Gradient Boosting achieved the lowest average MAE and RMSE.

## 4. Product-wise Best Models

| Product | Best Model | MAE |
|---|---|---:|
| 21212 | Lag-7 Baseline | 113.04 |
| 22197 | Random Forest | 218.50 |
| 84077 | Random Forest | 165.45 |
| 85099B | Random Forest | 140.72 |
| 85123A | Lag-1 Baseline | 101.17 |

## 5. Key Findings

- Hist Gradient Boosting achieved the best average performance.
- Random Forest performed best for three out of five products.
- Lag-7 performed best for product 21212.
- Lag-1 performed best for product 85123A.
- Product-specific model selection may improve forecasting performance.
- Both machine learning models improved upon the overall baseline metrics.

## 6. Limitations

- Only five high-coverage products were evaluated.
- The dataset covers historical transactions from 2009 to 2011.
- The test set represents one chronological holdout period.
- Evaluation uses rolling one-step-ahead predictions with actual recent demand available.
- Negative R² values indicate that the models still have room for improvement.
- Lag-7 represents seven previous retailer-active observations, not necessarily seven calendar days.

## 7. Conclusion

Hist Gradient Boosting is the strongest overall model in this experiment based on average product-level MAE and RMSE.

However, Random Forest and simpler baselines outperform it for individual products. Further validation is required before selecting a production forecasting strategy.
