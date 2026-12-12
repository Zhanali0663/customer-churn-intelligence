# Data card: UCI Online Retail II

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset 502 - https://archive.ics.uci.edu/dataset/502/online+retail+ii |
| Download URL | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip |
| SHA-256 (zip) | `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` (verified by `churn data`) |
| License | CC BY 4.0 |
| Citation | Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D |
| Period | 2009-12-01 .. 2011-12-09 |
| Grain | one row per invoice line |
| Business | UK-based, non-store online retailer of all-occasion gifts; many customers are wholesalers |

## Fields
`Invoice` (prefix `C` = cancellation), `StockCode`, `Description`, `Quantity`, `InvoiceDate`,
`Price` (GBP per unit), `Customer ID`, `Country`.

## Cleaning rules (counts in `reports/metrics/cleaning.json`)
1. Drop exact duplicate lines (the two yearly sheets also overlap on 2010-12-01..09).
2. Drop lines without `Customer ID` - guest checkouts cannot be tracked over time.
3. Keep only product stock codes (`^\d{5}[A-Za-z]{0,2}$`); drop postage, bank charges, manual
   adjustments, Amazon fees, samples, tests.
4. Drop non-positive prices (bad debt adjustments, free samples) and zero quantities.
5. `is_return` = cancellation invoice or negative quantity; returns carry negative revenue.

## Known limitations
* Wholesale customers dominate revenue; per-customer spend is extremely heavy-tailed.
* No marketing/contact history -> the causal effect of a retention campaign is not observable.
* No demographic data (by design: nothing sensitive is modelled).
