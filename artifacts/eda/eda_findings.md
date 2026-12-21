
# RetailSense — Exploratory Data Analysis Findings

## 1. Dataset Overview

- Cleaned sales transactions: 1,041,670
- Unique invoices: 40,077
- Unique products: 4,917
- Identified customers: 5,878
- Countries: 43
- Total revenue: £20,972,594.57

## 2. Data Quality Findings

- Missing customer IDs: 236,121 (22.67%)
- Exact duplicate occurrences: 26,124 (2.51%)
- Outliers were identified in quantity, price and revenue.
- Duplicate records and extreme observations were retained pending further investigation.
- Six identified non-merchandise stock codes were excluded from the merchandise dataset.

## 3. Geographical Sales Analysis

- UK contributes approximately 85.21% of total revenue.
- EIRE, Netherlands, Germany and France are the next major markets.
- Sales are geographically concentrated in the UK.

## 4. Monthly Sales Analysis

- November 2011 was the highest-revenue month.
- September to November showed seasonal revenue peaks.
- December 2011 is incomplete because the dataset ends on December 9.

## 5. Product Analysis

- REGENCY CAKESTAND 3 TIER was the highest-revenue product in the original product summary.
- Product rankings must distinguish merchandise from service and financial entries.
- Bulk transactions can substantially influence product revenue and quantity rankings.

## 6. Transaction Quantity Distribution

Based on a 200,000-row sample:

- Distribution is heavily right-skewed.
- Most transaction lines contain relatively small quantities.
- Possible pack-size clusters appear around 6, 12, 24 and 48 units.
- A small number of transactions contain much larger quantities.

## 7. Unit Price Distribution

Based on a 200,000-row sample:

- Most merchandise transaction lines involve low-priced products.
- The distribution is right-skewed.
- Several recurring price-point clusters are visible.
- High-priced observations require investigation rather than automatic removal.

## 8. Revenue per Transaction Line

Based on a 200,000-row sample:

- Revenue per line is heavily right-skewed.
- Most transaction lines generate less than £20.
- Bulk purchases contribute to the high-revenue tail.

## 9. Data Preparation Decisions

- Preserve the cleaned master sales dataset.
- Keep missing customer IDs for sales analysis.
- Exclude unidentified customers from customer-level modelling.
- Retain duplicate records until their validity is established.
- Use the merchandise-only dataset for product demand analysis.
- Investigate extreme quantities and prices before deciding whether to exclude them from modelling.

## 10. Generated Visualizations

- monthly_revenue_trend.png
- country_revenue.png
- top_products_revenue.png
- top_products_quantity.png
- quantity_distribution.png
- quantity_distribution_zoomed.png
- price_distribution.png
- revenue_distribution.png
