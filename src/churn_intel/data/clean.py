"""Raw Excel -> clean, typed transaction table.

Each rule below is a deliberate business decision; the number of rows removed by every rule is
written to ``reports/metrics/cleaning.json`` so the cleaning is auditable, not a black box.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any

import polars as pl

log = logging.getLogger(__name__)

RAW_COLUMNS = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_ts",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}

# Real products have a 5-digit stock code (optionally with a letter variant, e.g. 85123A).
# Everything else is postage, bank charges, manual adjustments, Amazon fees, tests, ...
PRODUCT_CODE_PATTERN = r"^\d{5}[A-Za-z]{0,2}$"

TRANSACTION_SCHEMA = {
    "invoice": pl.String,
    "stock_code": pl.String,
    "description": pl.String,
    "quantity": pl.Int64,
    "invoice_ts": pl.Datetime("us"),
    "price": pl.Float64,
    "customer_id": pl.Int64,
    "country": pl.String,
    "is_return": pl.Boolean,
    "revenue": pl.Float64,
}


def read_raw_excel(zip_path: Path) -> pl.DataFrame:
    """Read both yearly sheets of the UCI workbook (fast Rust ``calamine`` engine)."""
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
        xlsx = zip_path.parent / Path(member).name
        if not xlsx.exists():
            zf.extract(member, zip_path.parent)
            (zip_path.parent / member).replace(xlsx)
    overrides = {"Invoice": pl.String, "StockCode": pl.String, "Customer ID": pl.Float64}
    sheets = pl.read_excel(xlsx, sheet_id=0, schema_overrides=overrides)
    frames = [df.select(list(RAW_COLUMNS)) for df in sheets.values()]
    log.info("read %d sheets: %s rows", len(frames), [f.height for f in frames])
    return pl.concat(frames, how="vertical_relaxed")


def clean_transactions(raw: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Apply the cleaning rules and return ``(clean_df, audit_report)``."""
    report: dict[str, Any] = {"rows_raw": raw.height}
    df = raw.rename(RAW_COLUMNS).with_columns(
        pl.col("invoice").cast(pl.String).str.strip_chars(),
        pl.col("stock_code").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("description").cast(pl.String).str.strip_chars(),
        pl.col("quantity").cast(pl.Int64),
        pl.col("invoice_ts").cast(pl.Datetime("us")),
        pl.col("price").cast(pl.Float64),
        pl.col("country").cast(pl.String),
    )

    rules: list[tuple[str, pl.Expr | None]] = [
        # The two yearly sheets overlap on 2010-12-01..09 and the source has duplicate lines.
        ("exact_duplicates", None),
        # Anonymous guest checkouts cannot be followed over time -> unusable for churn.
        ("missing_customer_id", pl.col("customer_id").is_not_null()),
        ("non_product_codes", pl.col("stock_code").str.contains(PRODUCT_CODE_PATTERN)),
        ("non_positive_price", pl.col("price") > 0),
        ("zero_quantity", pl.col("quantity") != 0),
    ]
    for name, predicate in rules:
        before = df.height
        df = df.unique(maintain_order=True) if predicate is None else df.filter(predicate)
        report[f"removed_{name}"] = before - df.height

    is_return = pl.col("invoice").str.starts_with("C") | (pl.col("quantity") < 0)
    line_value = pl.col("quantity").abs() * pl.col("price")
    df = df.with_columns(
        pl.col("customer_id").cast(pl.Int64),
        is_return.alias("is_return"),
        # Returns always carry negative revenue, whatever sign the source used.
        pl.when(is_return).then(-line_value).otherwise(line_value).alias("revenue"),
    ).select(list(TRANSACTION_SCHEMA))

    report.update(
        rows_clean=df.height,
        customers=df["customer_id"].n_unique(),
        invoices=df["invoice"].n_unique(),
        return_line_share=round(float(df["is_return"].mean() or 0.0), 4),  # type: ignore[arg-type]
        date_min=str(df["invoice_ts"].min()),
        date_max=str(df["invoice_ts"].max()),
        net_revenue=round(float(df["revenue"].sum()), 2),
    )
    return df, report


def validate_transactions(df: pl.DataFrame) -> None:
    """Fail fast if the clean table violates its contract."""
    problems: list[str] = []
    if dict(df.schema) != TRANSACTION_SCHEMA:
        problems.append(f"schema mismatch: {dict(df.schema)}")
    if df["customer_id"].null_count():
        problems.append("null customer_id")
    if (df["price"] <= 0).any():
        problems.append("non-positive price")
    if (df["quantity"] == 0).any():
        problems.append("zero quantity")
    sign_ok = (df["revenue"] < 0) == df["is_return"]
    if not sign_ok.all():
        problems.append("revenue sign disagrees with is_return")
    if problems:
        raise ValueError("transaction contract violated: " + "; ".join(problems))
