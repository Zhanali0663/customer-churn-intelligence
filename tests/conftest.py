from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from churn_intel.data.clean import TRANSACTION_SCHEMA


def make_tx(rows: list[tuple[int, str, datetime, int, float]]) -> pl.DataFrame:
    """rows: (customer_id, invoice, ts, quantity, price) -> clean transaction table."""
    df = pl.DataFrame(
        {
            "invoice": [r[1] for r in rows],
            "stock_code": ["85123A"] * len(rows),
            "description": ["ITEM"] * len(rows),
            "quantity": [r[3] for r in rows],
            "invoice_ts": [r[2] for r in rows],
            "price": [r[4] for r in rows],
            "customer_id": [r[0] for r in rows],
            "country": ["United Kingdom"] * len(rows),
        },
        schema_overrides={"invoice_ts": pl.Datetime("us")},
    )
    is_ret = pl.col("invoice").str.starts_with("C")
    return df.with_columns(
        is_ret.alias("is_return"),
        pl.when(is_ret)
        .then(-(pl.col("quantity").abs() * pl.col("price")))
        .otherwise(pl.col("quantity") * pl.col("price"))
        .alias("revenue"),
    ).select(list(TRANSACTION_SCHEMA))


@pytest.fixture
def small_tx() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = datetime(2010, 1, 1)
    rows = []
    inv = 500000
    for cust in range(1, 41):
        n = int(rng.integers(1, 15))
        for _ in range(n):
            inv += 1
            ts = start + timedelta(days=int(rng.integers(0, 600)), hours=int(rng.integers(8, 18)))
            rows.append((cust, str(inv), ts, int(rng.integers(1, 20)), float(rng.uniform(0.5, 10))))
        if rng.random() < 0.2:
            inv += 1
            rows.append((cust, f"C{inv}", start + timedelta(days=300), -2, 3.0))
    return make_tx(rows)
