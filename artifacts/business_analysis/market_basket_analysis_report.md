# RetailSense — Market Basket Analysis Report

## 1. Objective

Identify products frequently purchased together and discover
cross-selling opportunities using Market Basket Analysis.

## 2. Dataset Overview

- Source: UCI Online Retail II
- Dataset used: Merchandise sales
- Transaction lines: 1,037,431
- Unique invoices: 39,577
- Unique products: 4,911
- Average basket size: 25.08 products
- Median basket size: 15 products
- Maximum basket size: 1,109 products

Each invoice was treated as a basket. Repeated occurrences
of the same product within an invoice were counted once.

## 3. Methodology

The Apriori algorithm was applied to discover frequent
product combinations.

Configuration:
- Minimum support: 0.01
- Maximum itemset length: 3
- Low-memory mode: enabled

Results:
- Frequent itemsets: 1,336
- Association rules generated: 1,688

## 4. Association Rule Evaluation

Rules were filtered using:
- Support >= 0.01
- Confidence >= 0.30
- Lift > 1.0

Results:
- Original rules: 1,688
- Retained rules: 906
- Average support: 0.0142
- Average confidence: 0.4944
- Average lift: 12.83

## 5. Product Recommendation Extraction

Single-product-to-single-product rules were extracted
to produce more actionable cross-selling recommendations.

- Evaluated rules: 906
- Single-product recommendations: 489

### Top associations

| Product | Recommended product | Confidence | Lift |
|---|---|---:|---:|
| Poppy's Playhouse Livingroom | Poppy's Playhouse Kitchen | 84.04% | 44.83 |
| Pink Regency Teacup | Green Regency Teacup | 83.64% | 24.47 |
| Poppy's Playhouse Livingroom | Poppy's Playhouse Bedroom | 81.74% | 46.02 |
| Wooden Tree Christmas | Wooden Star Christmas | 79.02% | 40.72 |
| Blue Spotty Party Candles | Pink Spotty Party Candles | 77.58% | 38.05 |

## 6. Business Insights

1. Products from the same collection show strong
   co-purchasing patterns.
2. Matching household and gift products provide
   opportunities for cross-selling.
3. Complementary products can be recommended together.
4. Association rules can help inform product bundling
   and promotional strategies.

## 7. Visualizations

- `top_product_recommendations.png`

## 8. Limitations

- Results describe historical transactions from 2009–2011.
- Association does not imply causation.
- Customer identities are not required for invoice-level
  basket analysis.
- Rare products may not generate sufficiently frequent rules.
- Recommendations are based on co-occurrence, not price,
  stock availability, or individual customer preferences.
- The extracted rules are offline recommendations, not
  a deployed real-time recommendation engine.

## 9. Conclusion

RetailSense successfully identified frequent product
combinations and extracted 489 single-product associations.

These findings demonstrate how transaction-level
association mining can support cross-selling, product
bundling, and merchandising decisions.