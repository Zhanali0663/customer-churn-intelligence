"""Descriptive analytics in plain SQL (DuckDB over Parquet): cohort retention, RFM segments, seasonality.

These are the questions a business stakeholder asks *before* any model exists, and they also tell us
which features are worth building.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

COHORT_RETENTION_SQL = """
WITH buys AS (
    SELECT customer_id, date_trunc('month', invoice_ts) AS month
    FROM read_parquet($path) WHERE NOT is_return
),
first AS (SELECT customer_id, min(month) AS cohort FROM buys GROUP BY 1),
activity AS (
    SELECT DISTINCT f.cohort, b.customer_id,
           datediff('month', f.cohort, b.month) AS months_since_first
    FROM buys b JOIN first f USING (customer_id)
)
SELECT cohort, months_since_first,
       count(*) AS active_customers,
       count(*) / first_value(count(*)) OVER (
           PARTITION BY cohort ORDER BY months_since_first) AS retention
FROM activity
GROUP BY 1, 2
ORDER BY 1, 2
"""

RFM_SQL = """
WITH orders AS (
    SELECT customer_id, invoice, min(invoice_ts) AS ts, sum(revenue) AS revenue
    FROM read_parquet($path) WHERE NOT is_return GROUP BY 1, 2
),
snapshot AS (SELECT max(ts) + INTERVAL 1 DAY AS ref_ts FROM orders),
rfm AS (
    SELECT customer_id,
           datediff('day', max(ts), (SELECT ref_ts FROM snapshot)) AS recency_days,
           count(*) AS frequency,
           sum(revenue) AS monetary
    FROM orders GROUP BY 1
),
scored AS (
    SELECT *,
           6 - ntile(5) OVER (ORDER BY recency_days) AS r,
           ntile(5) OVER (ORDER BY frequency) AS f,
           ntile(5) OVER (ORDER BY monetary) AS m
    FROM rfm
)
SELECT *,
    CASE
        WHEN r >= 4 AND f >= 4 THEN 'Champions'
        WHEN r >= 3 AND f >= 3 THEN 'Loyal'
        WHEN r >= 4 AND f <= 2 THEN 'New / Promising'
        WHEN r = 3 AND f <= 2  THEN 'Needs attention'
        WHEN r <= 2 AND f >= 3 THEN 'At risk (valuable)'
        WHEN r <= 2 AND f <= 2 AND r = 2 THEN 'Hibernating'
        ELSE 'Lost'
    END AS segment
FROM scored
"""

MONTHLY_SQL = """
SELECT date_trunc('month', invoice_ts) AS month,
       sum(revenue) FILTER (WHERE NOT is_return) AS gross_revenue,
       -sum(revenue) FILTER (WHERE is_return) AS returned_revenue,
       count(DISTINCT customer_id) AS active_customers,
       count(DISTINCT invoice) FILTER (WHERE NOT is_return) AS orders
FROM read_parquet($path)
GROUP BY 1 ORDER BY 1
"""


def _query(sql: str, parquet: Path) -> pd.DataFrame:
    with duckdb.connect() as con:
        return con.execute(sql, {"path": str(parquet)}).df()


def cohort_retention(parquet: Path) -> pd.DataFrame:
    return _query(COHORT_RETENTION_SQL, parquet)


def rfm_segments(parquet: Path) -> pd.DataFrame:
    return _query(RFM_SQL, parquet)


def monthly_kpis(parquet: Path) -> pd.DataFrame:
    return _query(MONTHLY_SQL, parquet)


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    total = rfm["monetary"].sum()
    out = (
        rfm.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            revenue=("monetary", "sum"),
            median_recency=("recency_days", "median"),
        )
        .assign(revenue_share=lambda d: d["revenue"] / total)
        .sort_values("revenue", ascending=False)
    )
    return out
