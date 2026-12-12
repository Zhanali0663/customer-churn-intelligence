# ADR-0001: Churn = no purchase in the next 90 days, scored on monthly snapshots

**Status:** accepted

## Context
Online Retail II is a non-contractual business: customers never "cancel", they just stop buying.
There is no churn column - the label has to be *defined*, and the definition drives everything else.

## Decision
* At each monthly cutoff `c`, a customer is **scored** if they bought at least once in the 365 days
  before `c` (older customers are already lost; scoring them inflates metrics with easy negatives).
* **Label:** `churn = 1` if the customer places no (non-return) order in `[c, c + 90 days)`.
* 90 days because the median inter-purchase gap of repeat customers is ~1-2 months: a 30-day window
  would label normal rhythm as churn, a 180-day window would leave too little time to react and
  too few labelled cutoffs.
* Stacking 18 cutoffs turns ~5.9k customers into ~45k scoring events and mirrors production
  (score everyone on the 1st of each month).

## Consequences
* The same customer appears at many cutoffs -> rows are correlated. Splits are therefore by
  **time**, never random (ADR-0002), and bootstrap CIs are reported as approximate.
* The horizon is a parameter (`labels.horizon_days`); the pipeline and tests are horizon-agnostic.
