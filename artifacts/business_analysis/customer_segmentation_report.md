# RetailSense — Customer Segmentation Report

## 1. Objective

Segment identified retail customers using RFM (Recency, Frequency, Monetary) analysis and K-Means clustering to identify customer behavior patterns and support targeted marketing decisions.

## 2. Dataset

- Source: UCI Online Retail II
- Dataset used: Merchandise sales
- Identified customers: 5,853
- Customer-level features: Recency, Frequency, Monetary
- Missing customer IDs excluded from customer-level analysis.

## 3. Methodology

1. Calculated customer-level RFM metrics.
2. Applied log1p transformation to reduce feature skewness.
3. Standardized the three features using StandardScaler.
4. Evaluated K-Means clustering for K = 2 to 10.
5. Compared candidate cluster counts using inertia, silhouette scores, and business interpretability.
6. Selected K = 4 for more actionable customer segmentation.
7. Generated final customer assignments and validated the output.

## 4. Model Evaluation

| Clusters | Silhouette Score |
|---|---:|
| 2 | 0.4409 |
| 3 | 0.3481 |
| 4 | 0.3682 |
| 5 | 0.3493 |
| 6 | 0.3381 |
| 7 | 0.3089 |
| 8 | 0.2906 |
| 9 | 0.2885 |
| 10 | 0.2824 |

K = 2 achieved the highest silhouette score. K = 4 was selected as a business-oriented compromise, offering more actionable customer groups while retaining reasonable cluster separation.

## 5. Customer Segments

| Segment | Customers | Share |
|---|---:|---:|
| Recent Low-Frequency Customers | 1,259 | 21.51% |
| High-Value Loyal Customers | 1,189 | 20.31% |
| At-Risk Customers | 1,453 | 24.82% |
| Dormant Customers | 1,952 | 33.35% |

### Segment interpretations

**Recent Low-Frequency Customers**

Recently purchased customers with relatively few invoices. Encourage repeat purchases through product recommendations and introductory loyalty incentives.

**High-Value Loyal Customers**

Recent, frequent purchasers with high spending. Focus on retention, personalized offers, loyalty rewards, and premium product recommendations.

**At-Risk Customers**

Customers with a meaningful purchasing history but a longer gap since their last purchase. Consider targeted re-engagement campaigns.

**Dormant Customers**

Customers with long purchase gaps and generally low purchasing activity. Test low-cost win-back campaigns before allocating substantial retention budgets.

## 6. Validation

- Total customer records: 5,853
- Duplicate customer IDs: 0
- Missing values: 0
- Cluster-to-segment mapping: Valid
- Final output: `data/features/customer_segments.csv`

## 7. Business Value

Customer segmentation can help retailers:

- Prioritize high-value customer retention.
- Identify customers who may need re-engagement.
- Design targeted marketing campaigns.
- Allocate promotional budgets more effectively.
- Understand differences in purchasing behavior.

## 8. Limitations

- K-Means assumes distance-based cluster structure.
- Customer behavior is measured over a historical dataset ending in December 2011.
- The chosen K = 4 prioritizes business interpretability over the highest silhouette score.
- Segment labels are descriptive interpretations, not verified customer classifications.
- Campaign effectiveness has not yet been experimentally validated.

## 9. Conclusion

The RetailSense customer intelligence pipeline successfully transformed historical transaction data into four interpretable customer segments. These segments provide a foundation for targeted marketing analysis and future customer behavior modeling.