# RetailSense — Forecasting vs Classification Impact Analysis

## 1. Objective

The objective of this analysis is to investigate whether the trained Random Forest spike classifier can help explain or improve the performance of the improved Gradient Boosting demand forecasting model.

The analysis compares forecasting errors across observations classified as normal demand or potential demand spikes.

**Important:** This is an impact analysis, not proof that combining the two models improves forecasting performance.

## 2. Models Used

### Demand Forecasting Model

- Model: Improved HistGradientBoostingRegressor
- Test observations: 590
- MAE: 170.11
- RMSE: 336.13
- R²: -0.0206

### Spike Classification Model

- Model: RandomForestClassifier
- Test observations: 590
- Classification threshold: 0.50
- Accuracy: 68.64%
- Precision: 5.91%
- Recall: 52.38%
- F1-score: 0.1063
- PR-AUC: 0.076

Both models were evaluated over the same chronological test period.

## 3. Forecasting Error by Classifier Prediction

The forecasting model's errors were grouped according to the spike classifier's predictions.

| Classifier Prediction | Observations | MAE | RMSE | Mean Error |
|---|---:|---:|---:|---:|
| Predicted Normal | 404 | 150.83 | 279.48 | +11.23 |
| Predicted Spike | 186 | 212.00 | 434.44 | +80.76 |

Observations flagged as potential spikes had approximately 40.5% higher MAE than observations classified as normal.

This suggests that the classifier identifies a group of observations where forecasting is more difficult on average.

However, the predicted-spike group contains many false positives.

## 4. Forecasting Error by Actual Demand Type

| Actual Demand Type | Observations | MAE | RMSE | Mean Error |
|---|---:|---:|---:|---:|
| Normal Demand | 569 | 136.08 | 183.64 | +74.63 |
| Actual Demand Spikes | 21 | 1,092.11 | 1,503.52 | -1,090.68 |

Actual demand spikes had approximately eight times the MAE of normal-demand observations.

The forecasting model substantially underestimated many of these unusually high-demand observations.

## 5. Classifier Outcome Analysis

The following table evaluates forecasting errors for each classification outcome.

| Classification Outcome | Count | Average Absolute Forecast Error |
|---|---:|---:|
| True Negative | 394 | 124.07 |
| False Positive | 175 | 163.12 |
| False Negative | 10 | 1,204.96 |
| True Positive | 11 | 989.52 |

### Interpretation

**True Negatives:** The classifier correctly identified normal-demand observations. These generally had lower forecasting errors.

**False Positives:** The classifier incorrectly flagged normal demand as a spike. These observations had higher forecasting errors on average than true negatives, but were not actual spikes.

**False Negatives:** The classifier missed actual demand spikes. These observations had particularly high forecasting errors.

**True Positives:** The classifier correctly identified 11 actual spikes, but forecasting errors remained high even for these correctly detected observations.

The classifier can identify some difficult periods, but identification alone does not correct forecasting errors.

## 6. Key Findings

1. Actual demand spikes are significantly more difficult to forecast than normal demand.
2. The classifier identified 11 out of 21 actual test-period spikes.
3. The classifier generated 175 false positives.
4. Classifier-flagged observations had higher forecasting MAE than non-flagged observations.
5. Both correctly identified and missed spikes had substantial forecasting errors.
6. The classifier does not currently provide sufficiently reliable predictions for automatic forecasting adjustments.

## 7. Why a Two-Stage Forecasting System Was Not Adopted

A possible approach would be to use the classifier to identify potential spikes and then switch to a separate forecasting strategy.

However, the current results do not justify this approach.

The classifier has low precision (5.91%), meaning most observations it flags are not actual spikes.

Automatically changing forecasting behavior based on these predictions could introduce unnecessary adjustments and potentially worsen performance.

Therefore, the classifier remains an experimental analytical component rather than an active forecasting controller.

## 8. Limitations

- Evaluation uses one chronological test period.
- The test set contains only 21 actual spikes.
- The spike definition is exploratory and threshold-dependent.
- Classification precision is very low.
- Forecasting errors are influenced by product-specific demand patterns.
- The analysis measures association between classifier predictions and forecasting errors; it does not establish causation.
- No controlled experiment has demonstrated improvement from integrating the classifier into the forecasting pipeline.

## 9. Conclusion

The analysis demonstrates that demand spikes are a major challenge for the RetailSense forecasting model.

The Random Forest classifier provides some ability to identify unusual demand observations, but its high false-positive rate prevents reliable automated integration.

The current approach therefore retains forecasting and classification as separate analytical components.

Future improvements should focus on better spike detection, product-specific modeling, additional historical features, and controlled experiments comparing integrated forecasting strategies against the existing baseline.

**Status:** Forecasting vs. classification impact analysis completed and documented.