# ADR-0003: PR-AUC for model selection, expected profit for the decision

**Status:** accepted

## Context
Accuracy is meaningless at a ~50 % base rate that differs per cutoff, and ROC-AUC rewards ranking
of customers nobody will ever contact. The business does not want "a churn score"; it wants a
**contact list** that makes money.

## Decision
1. **Selection metric:** PR-AUC (average precision) on validation; ROC-AUC, Brier, log-loss, ECE
   and lift@10 % are reported alongside. Differences between models are judged with a **paired
   bootstrap** on the same test rows, not by eyeballing two numbers.
2. **Calibration matters:** the decision multiplies probabilities by money, so a model whose
   probabilities are off by 10 points mis-prices every customer. Reliability diagrams + ECE are
   part of the report.
3. **Decision rule:** contact customer *i* iff
   `E[profit_i] = p_i * s * v_i * m - r * v_i * ((1 - p_i) + p_i * s) - c > 0`
   (success rate `s`, value at stake `v`, margin `m`, voucher rate `r`, contact cost `c`).
   All assumptions live in `params.yaml`; a sensitivity grid shows the conclusion survives
   when they are wrong.

## Consequences
* "Rank by probability" and "rank by expected profit" are different policies; the report compares
  both against rule-based and naive baselines on realised test-period profit.
* Without a randomised campaign we cannot estimate the true treatment effect `s`; this is the main
  limitation and the first thing to do in production (A/B test or uplift model, see MODEL_CARD).
