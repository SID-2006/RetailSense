# Customer Lifetime Value (CLV) Analysis

## 1. Objective

Analyze historical customer value using transaction history to identify high-value customers and understand purchasing behavior.

## 2. Methodology

The analysis uses the UCI Online Retail II merchandise dataset.

For each identified customer, the following metrics were calculated:

- **Total Revenue:** Sum of the customer's historical transaction revenue.
- **Total Orders:** Number of distinct invoices associated with the customer.
- **First Purchase:** Date of the customer's first recorded purchase.
- **Last Purchase:** Date of the customer's most recent recorded purchase.
- **Customer Lifespan:** Difference between first and last purchase dates.
- **Average Order Value (AOV):** Historical revenue divided by distinct orders.

Customers without Customer IDs were excluded.

## 3. Key Findings

- Identified customers analyzed: 5,853.
- Historical customer-attributed revenue: £17,449,080.69.
- Average customer revenue: £2,981.22.
- Median customer revenue: £883.73.
- Average orders per customer: approximately 6.26.
- Median orders per customer: 3.
- Highest historical customer revenue: £608,821.65.
- Highest observed order frequency: 376 orders.

## 4. Top Historical Customers

| Customer ID | Historical Revenue | Orders |
|---|---:|---:|
| 18102 | £608,821.65 | 145 |
| 14646 | £526,751.52 | 145 |
| 14156 | £305,228.63 | 145 |
| 14911 | £284,044.61 | 376 |
| 17450 | £246,973.09 | 51 |

## 5. Business Recommendations

1. **VIP customer programs:** Provide personalized benefits and loyalty rewards to high-value customers.
2. **Retention campaigns:** Prioritize customers with high historical value who have not purchased recently.
3. **Cross-selling:** Recommend complementary products based on historical purchasing behavior.
4. **Customer monitoring:** Track changes in order frequency and average order value.
5. **Value-based segmentation:** Combine CLV metrics with RFM segments to prioritize marketing resources.

## 6. Limitations

- This is historical CLV, not predictive lifetime value.
- Revenue is not profit; product costs, operating expenses, and acquisition costs are unavailable.
- Transactions without Customer IDs were excluded.
- Historical purchasing behavior does not guarantee future revenue.
- Customer lifespan is measured using the observed first and last purchase dates, not the customer's actual lifetime.

## 7. Output Files

- `data/features/customer_clv.csv`
- `artifacts/eda/customer_clv_distribution.png`
- `artifacts/eda/top_15_customers_clv.png`
- `artifacts/eda/customer_aov_distribution.png`

## 8. Conclusion

Historical CLV analysis identifies the customers who contributed the most revenue during the observed period. Combined with RFM segmentation and cohort retention analysis, it provides a stronger foundation for customer prioritization, retention strategies, and customer intelligence.