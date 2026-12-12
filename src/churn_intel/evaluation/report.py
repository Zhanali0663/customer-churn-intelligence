"""Report stage: every figure in the README and ``reports/RESULTS.md`` is generated here from the
committed metrics/predictions, so the numbers in the docs can never drift from the code.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import shap
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from churn_intel.config import Params
from churn_intel.evaluation.business import Economics, policy_table, profit_curve, value_at_stake
from churn_intel.features.build import feature_columns

log = logging.getLogger(__name__)

# Validated categorical palette, assigned in fixed order; a model keeps its colour in every chart.
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {
    "logistic_regression": "#257de0",
    "lightgbm": "#f47230",
    "gru": "#00b894",
    "ensemble": "#6a4ce2",
    "recency_rule": "#9c9c9c",
}
MODEL_LABELS = {
    "recency_rule": "Recency rule",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM (Optuna)",
    "gru": "GRU + MLP (PyTorch)",
    "ensemble": "Ensemble (LGBM + GRU)",
}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#e76624", "#efefef", "#257de0"])


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "text.color": INK,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- analytics figures
def fig_monthly(kpis: pd.DataFrame, out: Path) -> None:
    kpis = kpis.assign(month=pd.to_datetime(kpis["month"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].bar(kpis["month"], kpis["gross_revenue"] / 1e3, width=20, color="#257de0")
    axes[0].set_title("Monthly gross revenue (GBP k)")
    axes[1].plot(kpis["month"], kpis["active_customers"], color="#257de0", marker="o", ms=4)
    axes[1].set_title("Monthly active customers")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(
        "Strong Q4 seasonality: November is ~2x an average month",
        x=0.01,
        ha="left",
        color=INK2,
        fontsize=10,
    )
    _save(fig, out / "monthly_kpis.png")


def fig_cohorts(ret: pd.DataFrame, out: Path) -> None:
    ret = ret.assign(cohort=pd.to_datetime(ret["cohort"]).dt.strftime("%Y-%m"))
    pivot = ret.pivot(index="cohort", columns="months_since_first", values="retention").iloc[:, :13]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(pivot.values, cmap=BLUES, vmin=0, vmax=0.5, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(pivot.values):
        if j > 0 and not np.isnan(v):
            ax.text(
                j,
                i,
                f"{v:.0%}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > 0.3 else INK,
            )
    ax.set_xlabel("Months since first purchase")
    ax.set_title("Monthly cohort retention: most customers never come back after month 0")
    fig.colorbar(im, ax=ax, fraction=0.03, format=mpl.ticker.PercentFormatter(1.0))
    _save(fig, out / "cohort_retention.png")


def fig_segments(seg: pd.DataFrame, out: Path) -> None:
    seg = seg.sort_values("revenue_share")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(seg["segment"], seg["revenue_share"], color="#257de0", height=0.6)
    for y, (share, n) in enumerate(zip(seg["revenue_share"], seg["customers"], strict=True)):
        ax.text(share + 0.005, y, f"{share:.0%}  ({n:,} customers)", va="center", fontsize=9)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_xlim(0, seg["revenue_share"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_title("RFM segments: share of lifetime revenue")
    _save(fig, out / "rfm_segments.png")


# ---------------------------------------------------------------- model figures
def fig_pr_curves(pred: pd.DataFrame, models: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    y = pred["churn"].to_numpy()
    for k in models:
        prec, rec, _ = precision_recall_curve(y, pred[f"p_{k}"])
        ax.plot(
            rec,
            prec,
            color=MODEL_COLORS[k],
            label=MODEL_LABELS[k],
            lw=2.4 if k == "lightgbm" else 1.8,
        )
    ax.axhline(y.mean(), color=INK2, ls="--", lw=1)
    ax.text(0.01, y.mean() - 0.04, f"base rate {y.mean():.0%}", color=INK2, fontsize=8)
    ax.set_xlabel("Recall (share of churners caught)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall on the held-out test cutoffs")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, out / "pr_curves.png")


def fig_calibration(pred: pd.DataFrame, models: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1, label="Perfect calibration")
    y = pred["churn"].to_numpy()
    for k in models:
        frac, mean = calibration_curve(y, pred[f"p_{k}"], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=5, color=MODEL_COLORS[k], label=MODEL_LABELS[k])
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Reliability diagram (test)")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, out / "calibration.png")


def fig_profit(pred: pd.DataFrame, champion: str, econ: Economics, out: Path) -> None:
    y = pred["churn"].to_numpy()
    v = value_at_stake(pred["revenue_365d"])
    p = pred[f"p_{champion}"].to_numpy()
    curves = {
        f"{MODEL_LABELS[champion]}: rank by expected profit": (
            econ.expected_profit(p, v),
            "#f47230",
        ),
        f"{MODEL_LABELS[champion]}: rank by churn probability": (p, "#257de0"),
        "Rule: rank by recency": (pred["recency_days"].to_numpy(dtype=float), "#9c9c9c"),
    }
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, (score, color) in curves.items():
        c = profit_curve(y, v, score, econ)
        ax.plot(c["share_contacted"], c["cum_profit"] / 1e3, color=color, label=name)
    best = profit_curve(y, v, econ.expected_profit(p, v), econ)
    i = int(best["cum_profit"].idxmax())
    ax.scatter(
        best.loc[i, "share_contacted"],
        best.loc[i, "cum_profit"] / 1e3,
        s=60,
        color="#f47230",
        edgecolor="white",
        linewidth=2,
        zorder=5,
    )
    ax.annotate(
        f"optimum: contact {best.loc[i, 'share_contacted']:.0%}\n"
        f"profit GBP {best.loc[i, 'cum_profit'] / 1e3:,.1f}k",
        (best.loc[i, "share_contacted"], best.loc[i, "cum_profit"] / 1e3),
        xytext=(15, -35),
        textcoords="offset points",
        fontsize=9,
    )
    ax.axhline(0, color=INK2, lw=1)
    # Zoom on the decision-relevant region; contacting (almost) everyone just loses money.
    peak = best["cum_profit"].max() / 1e3
    ax.set_ylim(-1.5 * peak, 1.6 * peak)
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of scored customers contacted (ranked)")
    ax.set_ylabel("Realised campaign profit (GBP k)")
    ax.set_title("Who to contact: profit of a retention campaign on the test cutoffs")
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, out / "profit_curve.png")


def fig_sensitivity(pred: pd.DataFrame, champion: str, base: Economics, out: Path) -> pd.DataFrame:
    """Is the model's value robust to the business assumptions we had to guess?"""
    y = pred["churn"].to_numpy()
    v = value_at_stake(pred["revenue_365d"])
    p = pred[f"p_{champion}"].to_numpy()
    success = [0.05, 0.1, 0.2, 0.3, 0.4]
    costs = [0.5, 1, 2, 5, 10]
    grid = np.zeros((len(costs), len(success)))
    for i, c in enumerate(costs):
        for j, s in enumerate(success):
            e = Economics(base.margin, s, c, base.voucher_rate)
            realised = e.expected_profit(y, v)
            model_sel = e.expected_profit(p, v) > 0
            grid[i, j] = realised[model_sel].sum() - max(realised.sum(), 0.0)  # vs best naive policy
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    lim = np.abs(grid).max() / 1e3
    im = ax.imshow(grid / 1e3, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(len(success)), [f"{s:.0%}" for s in success])
    ax.set_yticks(range(len(costs)), [f"GBP {c:g}" for c in costs])
    ax.set_xlabel("Campaign success rate (share of churners retained)")
    ax.set_ylabel("Cost per contact")
    ax.grid(False)
    for (i, j), val in np.ndenumerate(grid / 1e3):
        ax.text(j, i, f"{val:+.1f}k", ha="center", va="center", fontsize=8, color=INK)
    ax.set_title("Model profit minus best naive policy (GBP)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    _save(fig, out / "sensitivity.png")
    return pd.DataFrame(grid, index=costs, columns=success)


def fig_shap(params: Params, out: Path) -> list[tuple[str, float]]:
    df = pl.read_parquet(params.path(params.features.path)).filter(pl.col("split") == "test")
    feats = feature_columns(df)
    X = df.select(feats).to_pandas().astype(float).sample(n=min(3000, df.height), random_state=0)
    booster = lgb.Booster(model_file=str(params.path(params.train.models_dir) / "lightgbm.txt"))
    contrib = booster.predict(X, pred_contrib=True)  # exact TreeSHAP; last column = expected value
    sv = contrib[:, :-1]
    shap.summary_plot(sv, X, max_display=15, show=False, plot_size=(8, 6))
    plt.title("What drives churn risk (SHAP, LightGBM, test sample)")
    fig = plt.gcf()
    _save(fig, out / "shap_summary.png")
    imp = sorted(zip(feats, np.abs(sv).mean(axis=0), strict=True), key=lambda t: -t[1])
    return [(f, float(v)) for f, v in imp]


def fig_gru_history(history: list[dict[str, float]], out: Path) -> None:
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(h["epoch"], h["train_loss"], color="#00b894")
    axes[0].set_title("GRU training loss (BCE)")
    axes[1].plot(h["epoch"], h["val_pr_auc"], color="#00b894", marker="o", ms=4)
    best = h.loc[h["val_pr_auc"].idxmax()]
    axes[1].scatter(
        best["epoch"],
        best["val_pr_auc"],
        s=70,
        color="#00b894",
        edgecolor="white",
        linewidth=2,
        zorder=5,
    )
    axes[1].set_title(f"Validation PR-AUC (best epoch {int(best['epoch'])})")
    for ax in axes:
        ax.set_xlabel("Epoch")
    _save(fig, out / "gru_training.png")


def fig_churn_by_cutoff(params: Params, out: Path) -> None:
    df = pl.read_parquet(params.path(params.features.path))
    s = df.group_by("cutoff", "split").agg(pl.col("churn").mean(), pl.len()).sort("cutoff").to_pandas()
    colors = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "gap": "#c4c4c4"}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for split, g in s.groupby("split"):
        ax.bar(pd.to_datetime(g["cutoff"]), g["churn"], width=22, color=colors[split], label=split)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_title("90-day churn rate per monthly cutoff, coloured by split (gap = purged)")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    _save(fig, out / "churn_by_cutoff.png")


# ---------------------------------------------------------------- markdown
def _md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(params: Params) -> dict[str, Any]:
    _style()
    figs = params.path(params.evaluation.figures_dir)
    mdir = params.path(params.evaluation.metrics_path).parent
    metrics = json.loads(params.path(params.evaluation.metrics_path).read_text(encoding="utf-8"))
    cleaning = json.loads(params.path(params.data.cleaning_report).read_text(encoding="utf-8"))
    pred = pd.read_parquet(params.path(Path("data/processed/test_predictions.parquet")))
    champion = metrics["champion"]
    econ = Economics.from_cfg(params.business)
    models = ["recency_rule", "logistic_regression", "lightgbm", "gru", "ensemble"]

    fig_monthly(pd.read_csv(mdir / "monthly_kpis.csv"), figs)
    fig_cohorts(pd.read_csv(mdir / "cohort_retention.csv"), figs)
    seg = pd.read_csv(mdir / "rfm_segments.csv")
    fig_segments(seg, figs)
    fig_churn_by_cutoff(params, figs)
    fig_pr_curves(pred, models, figs)
    fig_calibration(pred, ["logistic_regression", "lightgbm", "gru"], figs)
    fig_profit(pred, champion, econ, figs)
    fig_sensitivity(pred, champion, econ, figs)
    importance = fig_shap(params, figs)
    fig_gru_history(metrics["gru"]["history"], figs)

    y = pred["churn"].to_numpy()
    v = value_at_stake(pred["revenue_365d"])
    policies = policy_table(y, v, pred[f"p_{champion}"], pred["recency_days"], econ, params.seed)
    policies.to_csv(mdir / "policies.csv", index=False)

    def model_rows(split: str) -> pd.DataFrame:
        rows = []
        for k in models:
            r = metrics[split][k]
            row = {
                "model": MODEL_LABELS[k],
                "PR-AUC": r["pr_auc"],
                "ROC-AUC": r["roc_auc"],
                "Brier": r["brier"],
                "ECE": r["ece"],
                "Lift@10%": r["lift@10%"],
            }
            if split == "test":
                lo, hi = r["pr_auc_ci95"]
                row["PR-AUC 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
            rows.append(row)
        return pd.DataFrame(rows)

    deltas = pd.DataFrame(
        [
            {
                "comparison": k.replace("_vs_logistic_regression", " vs logistic regression"),
                "delta PR-AUC": d["delta"],
                "95% CI": f"[{d['lo']:+.4f}, {d['hi']:+.4f}]",
            }
            for k, d in metrics["test_pr_auc_delta_vs_logreg"].items()
        ]
    )
    pol = policies.assign(realised_profit=policies["realised_profit"].round(0))
    top = pd.DataFrame(importance[:10], columns=["feature", "mean |SHAP|"])
    rows = metrics["rows"]
    md = f"""# Results (auto-generated by `churn report` - do not edit by hand)

## Data
- Raw lines: {cleaning["rows_raw"]:,} -> clean lines: {cleaning["rows_clean"]:,}
  ({cleaning["customers"]:,} customers, {cleaning["invoices"]:,} invoices,
  {cleaning["date_min"][:10]} .. {cleaning["date_max"][:10]})
- Removed: duplicates {cleaning["removed_exact_duplicates"]:,}, missing customer
  {cleaning["removed_missing_customer_id"]:,}, non-product codes {cleaning["removed_non_product_codes"]:,},
  non-positive price {cleaning["removed_non_positive_price"]:,}
- Snapshot rows: train {rows["train"]:,} | val {rows["val"]:,} | test {rows["test"]:,} |
  refit {rows["refit"]:,}; {metrics["n_features"]} features + 12x4 monthly sequence

## Validation (model selection) - champion: **{MODEL_LABELS[champion]}**
{_md_table(model_rows("validation"))}

## Test (held-out cutoffs {", ".join(str(c) for c in params.split.test_cutoffs)}, scored once)
{_md_table(model_rows("test"))}

### Is the improvement real? Paired bootstrap of PR-AUC vs logistic regression
{_md_table(deltas)}

## Business impact on the test cutoffs
Assumptions: margin {econ.margin:.0%}, campaign success {econ.success:.0%},
contact cost GBP {econ.contact_cost:g}, voucher {econ.voucher_rate:.0%} of expected spend.

{_md_table(pol, floatfmt=",.0f")}

## Top drivers (mean |SHAP|, LightGBM)
{_md_table(top)}

## Training cost (CPU, 2 threads)
{json.dumps(metrics["timings_s"])}
"""
    (params.path(Path("reports")) / "RESULTS.md").write_text(md, encoding="utf-8")
    log.info("report written")
    return {"policies": policies, "importance": importance}
