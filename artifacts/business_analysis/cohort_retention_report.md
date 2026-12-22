# Customer Cohort Retention Analysis

## 1. Objective

Analyze customer retention patterns by grouping customers according to their first purchase month and tracking their subsequent monthly purchasing activity.

## 2. Methodology

- Dataset: UCI Online Retail II merchandise transactions.
- Customers without Customer IDs were excluded.
- Cohorts were defined by each customer's first purchase month.
- Monthly activity was measured using distinct purchasing customers.
- Retention Rate = (Customers active in a given month / Original cohort size) × 100.
- Month 1 represents the customer's acquisition month.

## 3. Key Findings

- 5,853 identified customers were included.
- 25 monthly cohorts were analyzed from December 2009 to December 2011.
- The December 2009 cohort contained 952 customers.
- Its Month 2 retention was 35.08%.
- Its Month 12 retention was 49.58%.
- Retention patterns vary across cohorts, indicating differences in repeat purchasing behavior.
- High-value customer retention is particularly important given the concentration of historical revenue among High-Value Loyal Customers.

## 4. Business Recommendations

1. **Customer re-engagement:** Develop targeted campaigns for customers who have stopped purchasing.
2. **Early retention:** Encourage second purchases through follow-up communication and relevant offers.
3. **Loyalty programs:** Reward frequent and high-value customers to strengthen long-term relationships.
4. **Cohort monitoring:** Track retention rates monthly to identify changes in customer behavior.
5. **Targeted marketing:** Customize campaigns according to acquisition cohort and customer segment.

## 5. Limitations

- Customers without Customer IDs could not be included.
- The analysis measures purchasing activity, not customer profitability.
- Historical retention does not guarantee future customer behavior.
- December 2011 is incomplete because the dataset ends on December 9, 2011.
- Blank retention cells represent months not yet observed for a cohort, not zero retention.

## 6. Output Files

- `data/features/customer_cohorts.csv`
- `data/features/cohort_retention.csv`
- `artifacts/business_analysis/cohort_retention_heatmap.png`

## 7. Conclusion

Cohort analysis provides insight into repeat purchasing behavior and customer retention over time. Combined with RFM segmentation and historical CLV analysis, it helps identify customer groups that deserve retention-focused business strategies.