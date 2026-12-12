"""Snapshot-based labels and features.

For every monthly *cutoff* date ``c`` we pretend to be the business on that morning:

* **features** use only transactions with ``ts < c`` (the past),
* **label** ``churn = 1`` if the customer makes no purchase in ``[c, c + horizon)`` (the future),
* only customers who bought within ``max_recency_days`` before ``c`` are scored
  (someone silent for years is already lost, not "at risk").

Stacking cutoffs turns ~5.9k customers into tens of thousands of realistic scoring events and lets
us validate strictly forward in time. ``tests/test_features.py`` proves that no feature changes when
future transactions are altered.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

SEQ_CHANNELS = ("revenue", "orders", "quantity", "returns")
DAY = 86_400_000_000  # microseconds in a day (Datetime("us") arithmetic)


@dataclass(frozen=True)
class SnapshotSpec:
    horizon_days: int
    max_recency_days: int
    windows_days: tuple[int, ...]
    seq_months: int


def monthly_cutoffs(first: date, last: date) -> list[date]:
    out, y, m = [], first.year, first.month
    while date(y, m, 1) <= last:
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def to_orders(tx: pl.DataFrame) -> pl.DataFrame:
    """Collapse invoice lines into one row per (customer, invoice)."""
    return (
        tx.group_by("customer_id", "invoice")
        .agg(
            pl.col("invoice_ts").min().alias("ts"),
            pl.col("revenue").sum().alias("revenue"),
            pl.col("quantity").abs().sum().alias("quantity"),
            pl.len().alias("n_lines"),
            pl.col("stock_code").n_unique().alias("n_products"),
            pl.col("is_return").any().alias("is_return"),
            pl.col("country").first().alias("country"),
        )
        .sort("customer_id", "ts")
    )


def _tabular_features(
    hist: pl.DataFrame, tx_hist: pl.DataFrame, cutoff: datetime, spec: SnapshotSpec
) -> pl.DataFrame:
    """One row per customer, computed from history strictly before ``cutoff``."""
    c = pl.lit(cutoff)
    days_ago = (c - pl.col("ts")).dt.total_days()
    buys = hist.filter(~pl.col("is_return"))
    rets = hist.filter(pl.col("is_return"))

    gaps = (
        buys.sort("customer_id", "ts")
        .with_columns((pl.col("ts").diff().over("customer_id").dt.total_hours() / 24).alias("gap_days"))
        .group_by("customer_id")
        .agg(
            pl.col("gap_days").mean().alias("gap_mean_days"),
            pl.col("gap_days").std().alias("gap_std_days"),
            pl.col("gap_days").drop_nulls().last().alias("last_gap_days"),
        )
    )

    window_aggs: list[pl.Expr] = []
    for w in spec.windows_days:
        in_w = days_ago < w
        window_aggs += [
            pl.col("revenue").filter(in_w).sum().alias(f"revenue_{w}d"),
            pl.col("invoice").filter(in_w).n_unique().alias(f"orders_{w}d"),
            pl.col("quantity").filter(in_w).sum().alias(f"quantity_{w}d"),
        ]

    base = buys.group_by("customer_id").agg(
        days_ago.min().alias("recency_days"),
        days_ago.max().alias("tenure_days"),
        pl.col("invoice").n_unique().alias("orders_total"),
        pl.col("revenue").sum().alias("revenue_total"),
        pl.col("revenue").mean().alias("avg_order_value"),
        pl.col("revenue").max().alias("max_order_value"),
        pl.col("n_lines").mean().alias("avg_lines_per_order"),
        pl.col("quantity").mean().alias("avg_quantity_per_order"),
        pl.col("ts").dt.weekday().n_unique().alias("distinct_weekdays"),
        (pl.col("country").first() == "United Kingdom").cast(pl.Int8).alias("is_uk"),
        *window_aggs,
    )
    returns = rets.group_by("customer_id").agg(
        pl.len().alias("returns_total"),
        (-pl.col("revenue").sum()).alias("returned_value_total"),
    )
    products = (
        tx_hist.filter(~pl.col("is_return"))
        .group_by("customer_id")
        .agg(
            pl.col("stock_code").n_unique().alias("distinct_products"),
            pl.col("price").mean().alias("avg_unit_price"),
        )
    )

    feats = (
        base.join(gaps, on="customer_id", how="left")
        .join(returns, on="customer_id", how="left")
        .join(products, on="customer_id", how="left")
        .with_columns(
            pl.col("returns_total", "returned_value_total").fill_null(0),
        )
    )
    w_short, w_mid = 90, 180
    feats = feats.with_columns(
        (pl.col("returned_value_total") / (pl.col("revenue_total") + 1)).alias("return_rate"),
        # recency relative to the customer's own buying rhythm: >1 means "overdue"
        (pl.col("recency_days") / (pl.col("gap_mean_days") + 1)).alias("overdue_ratio"),
        (pl.col("orders_total") / (pl.col("tenure_days") / 30 + 1)).alias("orders_per_month"),
        # spend momentum: last 90d vs the 90d before that, in [-1, 1]
        (
            (pl.col(f"revenue_{w_short}d") - (pl.col(f"revenue_{w_mid}d") - pl.col(f"revenue_{w_short}d")))
            / (pl.col(f"revenue_{w_mid}d") + 1)
        ).alias("revenue_trend"),
        pl.lit(cutoff.month).cast(pl.Int8).alias("cutoff_month"),
    )
    return feats


def _sequences(hist: pl.DataFrame, cutoff: datetime, ids: pl.Series, months: int) -> np.ndarray:
    """``[n_customers, months, 4]`` tensor of 30-day buckets, oldest -> newest, log1p-scaled."""
    c = pl.lit(cutoff)
    bucketed = (
        hist.with_columns(((c - pl.col("ts")).dt.total_days() // 30).alias("bucket"))
        .filter(pl.col("bucket") < months)
        .group_by("customer_id", "bucket")
        .agg(
            pl.col("revenue").filter(~pl.col("is_return")).sum().alias("revenue"),
            (~pl.col("is_return")).sum().alias("orders"),
            pl.col("quantity").filter(~pl.col("is_return")).sum().alias("quantity"),
            pl.col("is_return").sum().alias("returns"),
        )
    )
    index = {cid: i for i, cid in enumerate(ids.to_list())}
    seq = np.zeros((len(index), months, len(SEQ_CHANNELS)), dtype=np.float32)
    rows = bucketed.filter(pl.col("customer_id").is_in(ids.implode()))
    cust = rows["customer_id"].to_numpy()
    pos = months - 1 - rows["bucket"].to_numpy().astype(int)  # newest bucket is last
    for ch, name in enumerate(SEQ_CHANNELS):
        vals = rows[name].to_numpy().astype(np.float32)
        seq[[index[c_] for c_ in cust], pos, ch] = np.log1p(np.clip(vals, 0, None))
    return seq


def build_snapshot(
    orders: pl.DataFrame, tx: pl.DataFrame, cutoff: date, spec: SnapshotSpec
) -> tuple[pl.DataFrame, np.ndarray]:
    """Features + labels for one cutoff, plus the aligned sequence tensor."""
    c = datetime(cutoff.year, cutoff.month, cutoff.day)
    end = c + timedelta(days=spec.horizon_days)
    hist = orders.filter(pl.col("ts") < c)
    tx_hist = tx.filter(pl.col("invoice_ts") < c)

    feats = _tabular_features(hist, tx_hist, c, spec).filter(pl.col("recency_days") < spec.max_recency_days)
    future = (
        orders.filter((pl.col("ts") >= c) & (pl.col("ts") < end))
        .group_by("customer_id")
        .agg(
            pl.col("revenue").filter(~pl.col("is_return")).sum().alias("future_revenue"),
            (~pl.col("is_return")).sum().alias("future_orders"),
        )
    )
    snap = (
        feats.join(future, on="customer_id", how="left")
        .with_columns(
            pl.col("future_revenue").fill_null(0.0),
            pl.col("future_orders").fill_null(0),
            pl.lit(cutoff).alias("cutoff"),
        )
        .with_columns((pl.col("future_orders") == 0).cast(pl.Int8).alias("churn"))
        .drop("future_orders")
        .sort("customer_id")
    )
    seq = _sequences(hist, c, snap["customer_id"], spec.seq_months)
    return snap, seq


def assign_split(cutoffs: pl.Series, val: list[date], test: list[date], horizon_days: int) -> pl.DataFrame:
    """Label each cutoff train / val / test / gap, plus the ``refit`` set used for the final model.

    A cutoff is usable for training only if its whole label window closes before the first
    evaluation cutoff ("purge gap"); otherwise its labels would contain evaluation-period facts.
    """
    h = timedelta(days=horizon_days)
    rows = []
    for c in cutoffs.unique().sort().to_list():
        if c in test:
            split = "test"
        elif c in val:
            split = "val"
        elif c + h <= min(val):
            split = "train"
        else:
            split = "gap"
        rows.append({"cutoff": c, "split": split, "refit": c + h <= min(test)})
    return pl.DataFrame(rows)


def build_dataset(
    tx: pl.DataFrame,
    cutoffs: list[date],
    spec: SnapshotSpec,
    val: list[date],
    test: list[date],
) -> tuple[pl.DataFrame, np.ndarray]:
    orders = to_orders(tx)
    snaps, seqs = [], []
    for c in cutoffs:
        snap, seq = build_snapshot(orders, tx, c, spec)
        snaps.append(snap)
        seqs.append(seq)
    data = pl.concat(snaps, how="vertical")
    splits = assign_split(data["cutoff"], val, test, spec.horizon_days)
    # Row order must stay aligned with the sequence tensor, so never rely on join ordering.
    data = data.with_row_index("_row").join(splits, on="cutoff", how="left").sort("_row").drop("_row")
    return data, np.concatenate(seqs, axis=0)


NON_FEATURES = {"customer_id", "cutoff", "churn", "future_revenue", "split", "refit"}


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES]
