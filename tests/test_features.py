from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from churn_intel.features.build import (
    SnapshotSpec,
    assign_split,
    build_dataset,
    build_snapshot,
    feature_columns,
    monthly_cutoffs,
    to_orders,
)
from tests.conftest import make_tx

SPEC = SnapshotSpec(horizon_days=90, max_recency_days=365, windows_days=(30, 90, 180, 365), seq_months=12)
CUTOFF = date(2011, 1, 1)


def test_monthly_cutoffs_inclusive() -> None:
    cs = monthly_cutoffs(date(2010, 11, 1), date(2011, 2, 1))
    assert cs == [date(2010, 11, 1), date(2010, 12, 1), date(2011, 1, 1), date(2011, 2, 1)]


def test_label_definition() -> None:
    tx = make_tx(
        [
            (1, "1", datetime(2010, 12, 1), 1, 10.0),  # buys again inside horizon -> stays
            (1, "2", datetime(2011, 2, 1), 1, 10.0),
            (2, "3", datetime(2010, 12, 1), 1, 10.0),  # buys only after horizon -> churn
            (2, "4", datetime(2011, 6, 1), 1, 10.0),
            (3, "5", datetime(2009, 1, 1), 1, 10.0),  # silent > 365 days -> not scored
        ]
    )
    snap, seq = build_snapshot(to_orders(tx), tx, CUTOFF, SPEC)
    labels = dict(zip(snap["customer_id"], snap["churn"], strict=True))
    assert labels == {1: 0, 2: 1}
    assert seq.shape == (2, 12, 4)
    assert snap.filter(pl.col("customer_id") == 1)["future_revenue"].item() == 10.0


def test_features_use_only_the_past(small_tx: pl.DataFrame) -> None:
    snap, _ = build_snapshot(to_orders(small_tx), small_tx, CUTOFF, SPEC)
    assert (snap["recency_days"] >= 0).all()
    assert (snap["tenure_days"] >= snap["recency_days"]).all()
    assert snap["revenue_30d"].le(snap["revenue_365d"] + 1e-9).all()


future_rows = st.lists(
    st.tuples(
        st.integers(1, 40),  # existing or new customers
        st.integers(0, 400),  # days after cutoff
        st.integers(1, 50),
        st.floats(0.1, 100, allow_nan=False),
    ),
    min_size=1,
    max_size=30,
)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(extra=future_rows)
def test_no_leakage_from_future_transactions(small_tx: pl.DataFrame, extra: list) -> None:
    """Property: appending ANY transactions dated >= cutoff never changes a single feature value."""
    c = datetime(CUTOFF.year, CUTOFF.month, CUTOFF.day)
    base_snap, base_seq = build_snapshot(to_orders(small_tx), small_tx, CUTOFF, SPEC)
    new = make_tx([(cid, f"9{i}", c + timedelta(days=d), q, p) for i, (cid, d, q, p) in enumerate(extra)])
    tx2 = pl.concat([small_tx, new])
    snap2, seq2 = build_snapshot(to_orders(tx2), tx2, CUTOFF, SPEC)
    feats = feature_columns(base_snap)
    assert base_snap["customer_id"].to_list() == snap2["customer_id"].to_list()
    assert base_snap.select(feats).equals(snap2.select(feats))
    np.testing.assert_array_equal(base_seq, seq2)


def test_purge_gap_split() -> None:
    cutoffs = pl.Series(monthly_cutoffs(date(2010, 4, 1), date(2011, 9, 1)))
    s = assign_split(cutoffs, [date(2011, 4, 1), date(2011, 5, 1)], [date(2011, 8, 1), date(2011, 9, 1)], 90)
    train = s.filter(pl.col("split") == "train")["cutoff"].to_list()
    refit = s.filter(pl.col("refit"))["cutoff"].to_list()
    assert max(train) + timedelta(days=90) <= date(2011, 4, 1)
    assert max(refit) + timedelta(days=90) <= date(2011, 8, 1)
    assert not set(refit) & {date(2011, 8, 1), date(2011, 9, 1)}
    assert "gap" in s["split"].to_list()


def test_build_dataset_aligns_sequences(small_tx: pl.DataFrame) -> None:
    cutoffs = monthly_cutoffs(date(2010, 6, 1), date(2011, 3, 1))
    df, seq = build_dataset(small_tx, cutoffs, SPEC, [date(2010, 12, 1)], [date(2011, 3, 1)])
    assert len(df) == len(seq)
    assert set(df["split"].unique()) <= {"train", "val", "test", "gap"}
    # sequence revenue in the newest bucket must equal log1p of the 30-day revenue
    newest = np.expm1(seq[:, -1, 0])
    np.testing.assert_allclose(newest, df["revenue_30d"].to_numpy(), rtol=1e-4, atol=1e-2)
