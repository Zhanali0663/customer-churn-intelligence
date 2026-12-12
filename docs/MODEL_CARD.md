# Model card: churn risk + retention decision

## Intended use
Monthly scoring of customers who bought in the last 365 days, to decide **who receives a retention
offer**. Output: P(no purchase in next 90 days), value at stake, expected campaign profit, contact
decision and the top SHAP drivers. Not intended for credit, pricing or any decision about
individuals beyond marketing contact.

## Model
* **Served champion:** ensemble = mean of LightGBM (34 tabular features, Optuna-tuned) and a
  GRU+MLP (12×4 monthly sequence + the same static features), selected on validation PR-AUC.
* LightGBM runs natively; the GRU runs in ONNX Runtime with preprocessing embedded in the graph.
* Without a sequence, the API falls back to LightGBM only and says so in `warnings`.

## Training data
UCI Online Retail II, 2009-12 .. 2011-12 (see DATA_CARD). Final fit on 14 monthly cutoffs
(2010-04 .. 2011-05, 49.6k rows) whose 90-day label windows close before the test period.

## Evaluation (test cutoffs 2011-08-01 and 2011-09-01, 8,650 scoring events, churn rate 53.7 %)
| Metric | Ensemble | LightGBM | Logistic regression | Recency rule |
|---|---|---|---|---|
| PR-AUC | 0.780 | 0.783 | 0.758 | 0.712 |
| ROC-AUC | 0.787 | 0.787 | 0.779 | 0.719 |
| Brier | 0.187 | 0.191 | 0.188 | 0.222 |
| ECE | 0.048 | 0.068 | 0.032 | 0.078 |

Bootstrap CIs and paired comparisons: `reports/RESULTS.md`.

## Limitations & risks
* **Causal gap:** the campaign success rate (20 %) is assumed, not measured. Targeting by
  P(churn) is not the same as targeting by *uplift*; a randomised pilot should come first.
* **Label shift:** the churn base rate moves with the season (53–63 % across cutoffs).
  Probabilities should be recalibrated monthly on the latest closed window.
* **Small and old data:** 5.9k customers, one retailer, 2009-2011, wholesalers dominate revenue.
  Re-validate before reuse elsewhere.
* **Seasonality dependence:** `cutoff_month` is the strongest feature; with only two years of
  data, each month is seen at most twice.
* **Fairness:** no personal attributes are used. Country (UK / non-UK) is a feature; non-UK
  customers are a minority and their error rates should be monitored separately.

## Monitoring plan (production)
Feature drift (PSI per feature, monthly), score distribution, realised churn of scored customers
after 90 days (delayed labels), calibration (ECE), and campaign profit vs. a random holdout group.
