from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
import pytest

from churn_intel.data.clean import clean_transactions, validate_transactions
from churn_intel.evaluation.business import Economics, policy_table, profit_curve
from churn_intel.evaluation.metrics import (
    METRICS,
    bootstrap_ci,
    classification_report,
    expected_calibration_error,
    lift_at,
    paired_bootstrap_delta,
)


def _raw() -> pl.DataFrame:
    ts = datetime(2010, 5, 1, 10)
    return pl.DataFrame(
        {
            "Invoice": ["1", "1", "1", "2", "C3", "4", "5", "6"],
            "StockCode": ["85123A", "85123A", "POST", "22423", "22423", "22423", "22423", "22423"],
            "Description": ["a"] * 8,
            "Quantity": [2, 2, 1, 1, -1, 1, 0, 3],
            "InvoiceDate": [ts] * 8,
            "Price": [2.5, 2.5, 18.0, 10.0, 10.0, 0.0, 1.0, 1.0],
            "Customer ID": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, None],
            "Country": ["United Kingdom"] * 8,
        }
    )


def test_cleaning_rules_and_audit() -> None:
    df, rep = clean_transactions(_raw())
    validate_transactions(df)
    assert rep["removed_exact_duplicates"] == 1
    assert rep["removed_missing_customer_id"] == 1
    assert rep["removed_non_product_codes"] == 1
    assert rep["removed_non_positive_price"] == 1
    assert rep["removed_zero_quantity"] == 1
    assert df.height == 3
    ret = df.filter(pl.col("is_return"))
    assert ret["revenue"].item() == -10.0


def test_validation_catches_bad_sign() -> None:
    df, _ = clean_transactions(_raw())
    with pytest.raises(ValueError, match="revenue sign"):
        validate_transactions(df.with_columns(pl.col("revenue").abs()))


def test_metrics_perfect_and_random() -> None:
    y = np.array([0, 0, 1, 1, 0, 1])
    rep = classification_report(y, y.astype(float))
    assert rep["pr_auc"] == pytest.approx(1.0)
    assert rep["roc_auc"] == pytest.approx(1.0)
    assert lift_at(y, y.astype(float), 0.5) == pytest.approx(2.0)
    assert expected_calibration_error(y, y.astype(float)) == pytest.approx(0.0)


def test_bootstrap_ci_brackets_point() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.6 + rng.random(400) * 0.5, 0, 1)
    point, lo, hi = bootstrap_ci(y, p, METRICS["roc_auc"], iters=200)
    assert lo <= point <= hi
    d, dlo, dhi = paired_bootstrap_delta(y, p, p, METRICS["roc_auc"], iters=50)
    assert d == 0 and dlo == 0 and dhi == 0


def test_expected_profit_formula() -> None:
    e = Economics(margin=0.3, success=0.2, contact_cost=2.0, voucher_rate=0.05)
    # certain churner worth 1000: 0.2*1000*0.3 - 0.05*1000*0.2 - 2 = 60 - 10 - 2
    assert e.expected_profit([1.0], [1000.0])[0] == pytest.approx(48.0)
    # certain stayer: only costs
    assert e.expected_profit([0.0], [1000.0])[0] == pytest.approx(-52.0)


def test_policies_oracle_is_upper_bound() -> None:
    rng = np.random.default_rng(0)
    n = 500
    y = rng.integers(0, 2, n)
    v = rng.uniform(10, 2000, n)
    p = np.clip(y * 0.5 + rng.random(n) * 0.5, 0, 1)
    e = Economics(0.3, 0.2, 2.0, 0.05)
    t = policy_table(y, v, p, rng.integers(0, 365, n), e).set_index("policy")
    oracle = t.loc["Oracle (perfect foresight)", "realised_profit"]
    assert (t["realised_profit"] <= oracle + 1e-9).all()
    assert t.loc["Do nothing", "realised_profit"] == 0
    curve = profit_curve(y, v, p, e)
    assert curve["k"].iloc[-1] == n
