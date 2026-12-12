"""Turn churn probabilities into a retention decision measured in money.

Per contacted customer *i* with churn probability ``p``, value-at-stake ``v`` (expected 90-day
revenue if they stay), gross margin ``m``, campaign success rate ``s``, contact cost ``c`` and
voucher cost rate ``r``:

    gain    = p * s * v * m                      # churners we save, times the profit they bring
    voucher = r * v * ((1 - p) + p * s)          # discount paid by everyone who buys after contact
    E[profit_i] = gain - voucher - c

Contact customer *i* iff ``E[profit_i] > 0``. On the test set we replace ``p`` by the true label to
measure the profit that a policy *actually* would have realised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from churn_intel.config import BusinessCfg


@dataclass(frozen=True)
class Economics:
    margin: float
    success: float
    contact_cost: float
    voucher_rate: float

    @classmethod
    def from_cfg(cls, cfg: BusinessCfg) -> Economics:
        return cls(cfg.gross_margin, cfg.campaign_success_rate, cfg.contact_cost, cfg.voucher_cost_rate)

    def expected_profit(self, p: ArrayLike, value: ArrayLike) -> NDArray[np.float64]:
        p_ = np.asarray(p, dtype=float)
        v = np.asarray(value, dtype=float)
        gain = p_ * self.success * v * self.margin
        voucher = self.voucher_rate * v * ((1 - p_) + p_ * self.success)
        return np.asarray(gain - voucher - self.contact_cost)


def value_at_stake(revenue_365d: ArrayLike) -> NDArray[np.float64]:
    """Quarterly spend run-rate: what a retained customer is expected to buy in the next 90 days."""
    return np.asarray(np.clip(np.asarray(revenue_365d, dtype=float), 0, None) / 4)


def profit_curve(
    y_true: ArrayLike, value: ArrayLike, ranking_score: ArrayLike, econ: Economics
) -> pd.DataFrame:
    """Realised cumulative profit when contacting the top-k customers ranked by ``ranking_score``."""
    y = np.asarray(y_true, dtype=float)
    order = np.argsort(-np.asarray(ranking_score, dtype=float), kind="stable")
    realised = econ.expected_profit(y, value)[order]
    k = np.arange(1, len(y) + 1)
    return pd.DataFrame({"k": k, "share_contacted": k / len(y), "cum_profit": np.cumsum(realised)})


def policy_table(
    y_true: ArrayLike,
    value: ArrayLike,
    proba: ArrayLike,
    recency_days: ArrayLike,
    econ: Economics,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare targeting policies on realised profit (the number a CFO cares about)."""
    y = np.asarray(y_true, dtype=float)
    v = np.asarray(value, dtype=float)
    p = np.asarray(proba, dtype=float)
    realised = econ.expected_profit(y, v)
    exp_model = econ.expected_profit(p, v)
    n = len(y)
    n_model = int((exp_model > 0).sum())
    rng = np.random.default_rng(seed)

    def top_k(score: NDArray[np.float64], k: int) -> NDArray[np.bool_]:
        sel = np.zeros(n, dtype=bool)
        sel[np.argsort(-score, kind="stable")[:k]] = True
        return sel

    policies = {
        "Do nothing": np.zeros(n, dtype=bool),
        "Contact everyone": np.ones(n, dtype=bool),
        "Random (same budget as model)": top_k(rng.random(n), n_model),
        "Rule: longest recency (same budget)": top_k(np.asarray(recency_days, float), n_model),
        "Model: highest churn prob (same budget)": top_k(p, n_model),
        "Model: expected profit > 0": exp_model > 0,
    }
    oracle = realised > 0
    rows = []
    for name, sel in {**policies, "Oracle (perfect foresight)": oracle}.items():
        rows.append(
            {
                "policy": name,
                "contacted": int(sel.sum()),
                "realised_profit": float(realised[sel].sum()),
                "churners_reached": int(y[sel].sum()),
            }
        )
    return pd.DataFrame(rows)
