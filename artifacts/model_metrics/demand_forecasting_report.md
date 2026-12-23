# RetailSense - Demand Forecasting & Spike Analysis

## 1. Objective

The objective of Day 6 was to develop and evaluate machine learning models for product-level demand forecasting, investigate demand spikes, and assess whether a classification model could identify unusually high-demand observations.

The experiments used historical sales data from the UCI Online Retail II dataset.

## 2. Dataset Preparation

### Daily demand aggregation

- Source: `data/processed/merchandise_sales.csv`
- Product-level daily records: 531,502
- Unique products: 4,911
- Observed sales dates: 604
- Date range: December 1, 2009 – December 9, 2011
- Total quantity sold: 11,403,317
- Total merchandise revenue: £20,127,654.27

The forecasting dataset focused on five products with at least 365 active sales days.

### Selected products

- 21212
- 22197
- 84077
- 85099B
- 85123A

The forecasting panel contained 3,020 observations (604 dates × 5 products).

Missing product sales on retailer-active dates were filled with zero. Dates when the retailer had no recorded sales were excluded rather than treated as zero-demand days.

## 3. Feature Engineering

The forecasting models used historical demand and calendar features.

### Historical demand features

- Lag 1, 7 and 14
- Rolling mean over 3, 7 and 14 observations
- Rolling standard deviation
- Demand change over 1 and 7 observations
- Demand volatility

All rolling features were shifted by one observation to prevent using the current target value.

### Calendar features

- Weekday
- Month
- Year

**Important:** Lag 7 represents seven previous retailer-active observations, not necessarily seven calendar days.

## 4. Forecasting Methodology

A chronological train-test split was used.

| Dataset | Observations |
|---|---:|
| Training | 2,360 |
| Testing | 590 |

- Training period: December 16, 2009 – July 24, 2011
- Testing period: July 25, 2011 – December 9, 2011

The evaluation represents rolling one-step-ahead forecasting: actual recent demand observations are available when generating subsequent predictions.

This is not a recursive multi-step forecasting experiment.

## 5. Forecasting Model Comparison

### Overall performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive Lag 1 | 194.70 | 460.17 | -0.9128 |
| Lag 7 Baseline | 189.97 | 432.62 | -0.6907 |
| Random Forest | 189.35 | 351.68 | -0.1172 |
| Gradient Boosting | 185.15 | 344.85 | -0.0743 |
| Improved Gradient Boosting | **170.11** | **336.13** | **-0.0206** |

The improved Gradient Boosting model achieved the lowest MAE and RMSE among the evaluated models.

Compared with the original Gradient Boosting model:

- MAE improved by approximately 8.12%.
- RMSE improved by approximately 2.53%.

The negative R² indicates that the model still did not outperform the test-set mean baseline on this evaluation. Further improvement is needed before considering production use.

### Improved model configuration

The improved model used:

- HistGradientBoostingRegressor
- 200 iterations
- Learning rate: 0.05
- Maximum leaf nodes: 15
- L2 regularization: 1.0
- One-hot encoding for product identity and calendar categories

Saved model:

`artifacts/models/improved_gradient_boosting_demand.pkl`

Predictions:

`artifacts/model_metrics/improved_gradient_boosting_predictions.csv`

## 6. Forecasting Error Analysis

The improved model's test results:

- Test observations: 590
- MAE: 170.11
- RMSE: 336.13
- Mean error (actual − predicted): +33.15
- Median absolute error: 113.63
- 90th percentile absolute error: 298.61

The model overpredicted 448 observations and underpredicted 142.

Demand spikes were a major source of forecasting error. Some unusually high-demand observations were substantially underestimated.

### Product-level observations

- Product 21212: average overprediction of approximately 90.46 units.
- Product 22197: average underprediction of approximately 103.60 units.
- Product 84077: average overprediction of approximately 85.91 units.
- Product 85099B: relatively balanced predictions.
- Product 85123A: average overprediction of approximately 99.90 units.

These differences indicate that forecasting performance varies considerably across products.

## 7. Demand Spike Investigation

An exploratory spike definition was used:

- Quantity sold ≥ 500 units.
- Quantity sold ≥ 3 times the previous seven-observation average.

This identified 123 potential demand spikes across the full forecasting dataset.

Of these, 21 occurred in the test period.

### Improved Gradient Boosting performance

| Observation type | Count | MAE | RMSE |
|---|---:|---:|---:|
| Normal demand | 569 | 136.08 | 183.64 |
| Demand spikes | 21 | 1,092.11 | 1,503.52 |

Although spikes represented a small proportion of test observations, they contributed approximately 22.85% of total absolute forecasting error.

This demonstrates that unusual demand events remain difficult for the forecasting model to predict.

## 8. Spike Classification

A Random Forest classifier was developed to identify potential demand spikes using historical demand and calendar features.

### Model configuration

- RandomForestClassifier
- 300 estimators
- Maximum depth: 8
- Class weight: balanced
- Minimum samples split: 5
- Minimum samples leaf: 3
- Random state: 42

The dataset was split chronologically, preserving the same test period used for forecasting.

### Classification results

| Metric | Result |
|---|---:|
| Accuracy | 68.64% |
| Precision | 5.91% |
| Recall | 52.38% |
| F1-score | 0.1063 |
| PR-AUC | 0.076 |
| ROC-AUC | 0.6155 |

Confusion matrix:

| | Predicted Normal | Predicted Spike |
|---|---:|---:|
| Actual Normal | 394 | 175 |
| Actual Spike | 10 | 11 |

The classifier identified 11 of the 21 actual test-period spikes but also generated 175 false positives.

Its low precision makes it unsuitable for directly triggering automated business decisions.

## 9. Classifier and Forecasting Impact Analysis

The classifier's predictions were compared with the improved forecasting model.

| Classifier prediction | Observations | Forecast MAE |
|---|---:|---:|
| Predicted Normal | 404 | 150.83 |
| Predicted Spike | 186 | 212.00 |

The classifier-flagged observations had higher forecasting error on average.

However, this does not establish that using the classifier improves forecasting performance. Its high false-positive rate and the errors on missed spikes indicate that further experimentation is necessary.

A two-stage forecasting system was therefore not adopted.

## 10. Spike Classifier Feature Importance

The final classifier's feature importance analysis showed:

### Importance by category

| Category | Importance |
|---|---:|
| Historical Demand | 76.28% |
| Calendar | 20.30% |
| Product Identity | 3.43% |

### Top individual features

| Feature | Importance |
|---|---:|
| Demand volatility | 12.55% |
| Weekday | 12.15% |
| Rolling mean 7 | 11.16% |
| Lag 7 | 8.76% |
| Rolling mean 14 | 8.06% |

Historical demand patterns contributed most to the classifier's decisions.

Feature importance describes model reliance, not causation or guaranteed predictive value on unseen data.

## 11. Key Findings

1. Historical demand features improved forecasting performance compared with the original baseline models.
2. Improved Gradient Boosting achieved the best overall MAE and RMSE.
3. Forecasting accuracy varied across products.
4. Demand spikes remained substantially harder to forecast than normal demand.
5. The spike classifier detected approximately half of the test spikes but generated many false alarms.
6. Historical demand and calendar features were more influential than product identity in the classifier.
7. Further experimentation is required before deploying either model in a real retail environment.

## 12. Limitations

- The analysis uses historical data from 2009–2011.
- Only five high-coverage products were selected for forecasting.
- Evaluation used one chronological holdout period.
- The forecasting experiment uses rolling one-step-ahead predictions, not recursive multi-step forecasts.
- Negative R² indicates that forecasting performance remains limited.
- The spike definition is exploratory and threshold-dependent.
- The classifier's low precision limits its usefulness for automated spike alerts.
- The models do not incorporate promotions, inventory, pricing changes, holidays, or external market conditions.
- The dataset's historical patterns may not represent current retail demand.

## 13. Conclusion

Day 6 established a complete experimental demand forecasting workflow for RetailSense.

The work included daily demand aggregation, time-aware feature engineering, chronological model evaluation, baseline comparisons, error analysis, demand spike investigation, spike classification, and feature importance analysis.

The improved Gradient Boosting model achieved the strongest overall forecasting results among the tested approaches, while the spike classifier demonstrated the challenges of detecting rare demand events.

The results provide a foundation for future improvements involving better temporal validation, product-specific models, additional external features, and more reliable spike detection.

**Day 6 status:** Demand forecasting and spike analysis experiments completed.

## 14. Actual vs. Predicted Demand Visualization

Actual and predicted demand were visualized for all five selected forecasting products using the improved Gradient Boosting model.

The comparison plots show actual sales quantities against model predictions over the chronological test period.

### Generated visualizations

- `artifacts/eda/actual_vs_predicted_21212.png`
- `artifacts/eda/actual_vs_predicted_22197.png`
- `artifacts/eda/actual_vs_predicted_84077.png`
- `artifacts/eda/actual_vs_predicted_85099B.png`
- `artifacts/eda/actual_vs_predicted_85123A.png`

These visualizations help identify:
- Differences between actual and predicted demand.
- Overprediction and underprediction patterns.
- Model performance during demand fluctuations.
- Unusual demand spikes that the model struggles to capture.

The plots complement numerical evaluation metrics such as MAE, RMSE, and R² by providing a visual understanding of forecasting performance.

**Visualization status:** Completed and verified.

## 15. Spike Classifier Visualizations

Four visualizations were generated to evaluate the trained Random Forest spike classification model using its 590 chronological test observations.

### Generated visualizations

1. `artifacts/eda/spike_classifier_confusion_matrix.png`
   - Displays true positives, true negatives, false positives, and false negatives.

2. `artifacts/eda/spike_classifier_precision_recall.png`
   - Illustrates the precision-recall trade-off.
   - Average precision (PR-AUC): 0.076.

3. `artifacts/eda/spike_classifier_detection_timeline.png`
   - Displays classification outcomes over time for the five selected products.
   - Distinguishes true positives, false positives, false negatives, and true negatives.

4. `artifacts/eda/spike_classifier_actual_vs_predicted_counts.png`
   - Compares actual and predicted counts for normal-demand and spike observations.

### Key observations

- Actual demand spikes: 21.
- Predicted demand spikes: 186.
- Correctly identified spikes: 11.
- Missed spikes: 10.
- False positive predictions: 175.

The visualizations demonstrate that the classifier identifies some unusual demand events but generates a substantial number of false alarms.

These results reinforce the need for further improvements before using the classifier for automated retail alerts.

**Visualization status:** Completed and verified.