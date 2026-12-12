# ADR-0002: Forward-in-time validation with a purge gap

**Status:** accepted

## Context
A random train/test split over snapshot rows leaks the future twice: the same customer is on both
sides, and a training label window (`c, c+90d`) can contain the very weeks we test on.
Leaky validation is the most common reason churn models look great offline and fail in production.

## Decision
| Set | Cutoffs | Use |
|---|---|---|
| train | every cutoff with `c + 90d <= 2011-04-01` | fit models |
| val | 2011-04-01, 2011-05-01 | Optuna, early stopping, **champion selection** |
| gap | cutoffs whose label window overlaps evaluation | dropped (purged) |
| refit | every cutoff with `c + 90d <= 2011-08-01` | final fit of the chosen configuration |
| test | 2011-08-01, 2011-09-01 | scored **once**, reported with bootstrap CIs |

* Features are computed only from transactions strictly before `c`; a Hypothesis property test
  (`tests/test_features.py`) appends random future transactions and asserts no feature changes.
* LightGBM boosting rounds are scaled by `refit_rows / train_rows`; the GRU is refit for the
  best validation epoch.

## Consequences
* Test cutoffs fall in autumn 2011 and their windows cover the Q4 peak, while most training
  windows do not -> the test set is *harder* than validation. We report that honestly instead of
  tuning on it.
