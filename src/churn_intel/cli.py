"""Command-line entry points; each command is one DVC stage (see dvc.yaml)."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import polars as pl
import typer

from churn_intel.config import load_params

app = typer.Typer(add_completion=False, help="Customer churn intelligence pipeline.")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("churn")


@app.command()
def data() -> None:
    """Download (checksum-verified) and clean the raw transactions."""
    from churn_intel.data.clean import clean_transactions, read_raw_excel, validate_transactions
    from churn_intel.data.download import download

    p = load_params()
    raw_zip = download(p.data.url, p.path(p.data.raw_zip), p.data.sha256)
    t = time.monotonic()
    raw = read_raw_excel(raw_zip)
    clean, report = clean_transactions(raw)
    validate_transactions(clean)
    out = p.path(p.data.transactions)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(out)
    rep = p.path(p.data.cleaning_report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("clean transactions: %s rows in %.0fs -> %s", clean.height, time.monotonic() - t, out)


@app.command()
def features() -> None:
    """Build leakage-safe snapshot features, labels and GRU sequences."""
    from churn_intel.features.build import SnapshotSpec, build_dataset, monthly_cutoffs

    p = load_params()
    tx = pl.read_parquet(p.path(p.data.transactions))
    spec = SnapshotSpec(
        horizon_days=p.labels.horizon_days,
        max_recency_days=p.labels.max_recency_days,
        windows_days=tuple(p.features.windows_days),
        seq_months=p.features.seq_months,
    )
    cutoffs = monthly_cutoffs(p.labels.first_cutoff, p.labels.last_cutoff)
    df, seq = build_dataset(tx, cutoffs, spec, p.split.val_cutoffs, p.split.test_cutoffs)
    out = p.path(p.features.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    np.savez_compressed(p.path(p.features.seq_path), seq=seq)
    summary = (
        df.group_by("split")
        .agg(
            pl.len().alias("rows"),
            pl.col("churn").mean().alias("churn_rate"),
            pl.col("cutoff").n_unique().alias("cutoffs"),
        )
        .sort("split")
    )
    log.info("features %s, sequences %s\n%s", df.shape, seq.shape, summary)


@app.command()
def analyze() -> None:
    """Descriptive SQL analytics: cohorts, RFM segments, monthly KPIs."""
    from churn_intel.analytics import cohorts

    p = load_params()
    tx = p.path(p.data.transactions)
    out = p.path(p.evaluation.metrics_path).parent
    cohorts.cohort_retention(tx).to_csv(out / "cohort_retention.csv", index=False)
    rfm = cohorts.rfm_segments(tx)
    rfm.to_csv(out / "rfm_customers.csv", index=False)
    cohorts.segment_summary(rfm).to_csv(out / "rfm_segments.csv")
    cohorts.monthly_kpis(tx).to_csv(out / "monthly_kpis.csv", index=False)
    log.info("analytics written to %s", out)


@app.command()
def train() -> None:
    """Fit the model ladder, select the champion on validation, score the test set once."""
    from churn_intel.models.train import run_training

    t = time.monotonic()
    metrics = run_training(load_params())
    log.info(
        "champion=%s test PR-AUC=%.4f (%.0fs total)",
        metrics["champion"],
        metrics["test"][metrics["champion"]]["pr_auc"],
        time.monotonic() - t,
    )


@app.command()
def package() -> None:
    """Bundle serving artifacts: today's scoring snapshot (no labels) + metrics next to the models."""
    import shutil
    from datetime import timedelta

    from churn_intel.features.build import SnapshotSpec, build_snapshot, to_orders

    p = load_params()
    tx = pl.read_parquet(p.path(p.data.transactions))
    asof = (tx["invoice_ts"].max() + timedelta(days=1)).date()  # type: ignore[operator,union-attr]
    spec = SnapshotSpec(
        p.labels.horizon_days,
        p.labels.max_recency_days,
        tuple(p.features.windows_days),
        p.features.seq_months,
    )
    snap, seq = build_snapshot(to_orders(tx), tx, asof, spec)
    models = p.path(p.train.models_dir)
    snap.drop("churn", "future_revenue").write_parquet(models / "latest_snapshot.parquet")
    np.savez_compressed(models / "latest_sequences.npz", seq=seq)
    shutil.copy(p.path(p.evaluation.metrics_path), models / "metrics.json")
    log.info("scoring snapshot as of %s: %d active customers", asof, snap.height)


@app.command()
def report() -> None:
    """Figures, SHAP, profit analysis and reports/RESULTS.md."""
    from churn_intel.evaluation.report import build_report

    build_report(load_params())


if __name__ == "__main__":
    app()
