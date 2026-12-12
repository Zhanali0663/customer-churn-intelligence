"""Gradio demo (Hugging Face Space): score customers, run what-if scenarios, plan a campaign.

Runs from the repo (`make demo`) or from the bundle produced by `scripts/build_space.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "src", HERE.parent / "src"):
    if candidate.exists():
        sys.path.insert(0, str(candidate))

import gradio as gr  # noqa: E402
import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from churn_intel.evaluation.business import Economics, value_at_stake  # noqa: E402
from churn_intel.serving.predictor import ChurnPredictor  # noqa: E402

BASE = HERE if (HERE / "models").exists() else HERE.parent
MODELS = BASE / "models"
PARAMS = yaml.safe_load((BASE / "params.yaml").read_text(encoding="utf-8"))
ECON = Economics(
    **{
        "margin": PARAMS["business"]["gross_margin"],
        "success": PARAMS["business"]["campaign_success_rate"],
        "contact_cost": PARAMS["business"]["contact_cost"],
        "voucher_rate": PARAMS["business"]["voucher_cost_rate"],
    }
)
PRED = ChurnPredictor(MODELS, ECON)
SNAP = pd.read_parquet(MODELS / "latest_snapshot.parquet").reset_index(drop=True)
SEQ = np.load(MODELS / "latest_sequences.npz")["seq"]
METRICS = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))

# Score the whole snapshot once at start-up (a few thousand rows: < 1 s).
_X = SNAP[PRED.features].astype(float)
SNAP["p_churn"], _ = PRED.predict_proba(_X, np.asarray(SEQ, dtype=np.float32))
SNAP["value_at_stake"] = value_at_stake(SNAP["revenue_365d"].to_numpy())
ASOF = "2011-12-10"

BLUE, ORANGE, GREEN, INK2 = "#257de0", "#f47230", "#00b894", "#666666"
NICE = {
    "recency_days": "Days since last order",
    "orders_total": "Orders (lifetime)",
    "revenue_365d": "Revenue last 365d (GBP)",
    "revenue_90d": "Revenue last 90d (GBP)",
    "overdue_ratio": "Overdue vs own rhythm",
    "tenure_days": "Customer age (days)",
    "avg_order_value": "Average order value",
    "return_rate": "Return rate",
}


def _drivers_plot(drivers: list[dict]) -> plt.Figure:
    d = pd.DataFrame(drivers).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3))
    colors = [ORANGE if s > 0 else BLUE for s in d["shap"]]
    labels = [f"{NICE.get(f, f)} = {v:,.1f}" for f, v in zip(d["feature"], d["value"], strict=True)]
    ax.barh(labels, d["shap"], color=colors, height=0.55)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Contribution to churn risk (log-odds)   orange = raises risk, blue = lowers")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _sequence_plot(seq_log: np.ndarray) -> plt.Figure:
    rev = np.expm1(seq_log[:, 0])
    fig, ax = plt.subplots(figsize=(6, 2.4))
    ax.bar(range(-len(rev) + 1, 1), rev, color=GREEN, width=0.7)
    ax.set_xlabel("Months before today (0 = last 30 days)")
    ax.set_ylabel("Revenue (GBP)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _verdict(p: dict) -> str:
    action = "CONTACT with a retention offer" if p["recommend_contact"] else "do NOT contact (not worth it)"
    return (
        f"### Churn risk: **{p['churn_probability']:.0%}** in the next 90 days\n"
        f"- Value at stake (expected 90-day spend if retained): **GBP {p['expected_value_at_stake']:,.0f}**\n"
        f"- Expected profit of a retention offer: **GBP {p['expected_campaign_profit']:,.2f}**\n"
        f"- Recommendation: **{action}**\n"
        f"- Model: `{p['model']}`" + ("" if not p["warnings"] else f"  \n_{'; '.join(p['warnings'][:2])}_")
    )


def score_existing(customer_id: float) -> tuple[str, plt.Figure | None, plt.Figure | None]:
    cid = int(customer_id)
    hits = SNAP.index[SNAP["customer_id"] == cid]
    if len(hits) == 0:
        return f"Customer {cid} is not active in the last 365 days (or does not exist).", None, None
    i = int(hits[0])
    row = SNAP.loc[i, PRED.features].astype(float)
    p = PRED.predict([row.where(row.notna(), None).to_dict()], np.expm1(SEQ[i : i + 1]).tolist())[0]
    from dataclasses import asdict

    pd_ = asdict(p)
    return _verdict(pd_), _drivers_plot(pd_["top_drivers"]), _sequence_plot(SEQ[i])


def what_if(recency, orders, rev365, rev90, aov, tenure, ret_rate) -> tuple[str, plt.Figure]:
    feats = {
        "recency_days": recency,
        "orders_total": orders,
        "revenue_365d": rev365,
        "revenue_90d": rev90,
        "avg_order_value": aov,
        "tenure_days": tenure,
        "return_rate": ret_rate,
        "revenue_total": max(rev365, rev90),
        "orders_365d": min(orders, max(1, orders)),
    }
    from dataclasses import asdict

    p = asdict(PRED.predict([feats])[0])
    return _verdict(p), _drivers_plot(p["top_drivers"])


def plan_campaign(success: float, cost: float, margin: float, voucher: float):
    e = Economics(margin, success, cost, voucher)
    profit = e.expected_profit(SNAP["p_churn"], SNAP["value_at_stake"])
    sel = profit > 0
    top = (
        SNAP.assign(expected_profit=profit)[sel]
        .sort_values("expected_profit", ascending=False)[
            [
                "customer_id",
                "p_churn",
                "value_at_stake",
                "expected_profit",
                "recency_days",
                "orders_total",
            ]
        ]
        .round({"p_churn": 3, "value_at_stake": 0, "expected_profit": 2, "recency_days": 0})
    )
    summary = (
        f"### Contact **{sel.sum():,}** of {len(SNAP):,} active customers\n"
        f"- Expected campaign profit: **GBP {profit[sel].sum():,.0f}**\n"
        f"- Contacting everyone instead: GBP {profit.sum():,.0f}\n"
        f"- Average churn risk of contacted: {SNAP.loc[sel, 'p_churn'].mean() if sel.any() else 0:.0%}"
    )
    path = HERE / "campaign_list.csv"
    top.to_csv(path, index=False)
    return summary, top.head(25), str(path)


def model_card() -> str:
    champ = METRICS["champion"]
    rows = ["| Model | Test PR-AUC | 95% CI | ROC-AUC | Brier |", "|---|---|---|---|---|"]
    for k, r in METRICS["test"].items():
        lo, hi = r["pr_auc_ci95"]
        rows.append(
            f"| {k}{' (champion)' if k == champ else ''} | {r['pr_auc']:.3f} | "
            f"[{lo:.3f}, {hi:.3f}] | {r['roc_auc']:.3f} | {r['brier']:.3f} |"
        )
    return (
        "## How it works\n"
        "Trained on ~1M real transactions of a UK online retailer (UCI Online Retail II, 2009-2011). "
        "Churn = no purchase in the next 90 days. Features use only data before each monthly cutoff; "
        "models are validated strictly forward in time.\n\n"
        f"Customers are scored as of **{ASOF}** (the day after the data ends).\n\n"
        + "\n".join(rows)
        + "\n\nSource code, tests and methodology: see the GitHub repository linked in the Space README."
    )


high_risk = (
    SNAP.sort_values("value_at_stake", ascending=False).query("p_churn > 0.5")["customer_id"].head(5).tolist()
)
loyal = SNAP.sort_values("p_churn")["customer_id"].head(3).tolist()

with gr.Blocks(title="Customer Churn Intelligence", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Customer Churn Intelligence\n"
        "Which customers of an online retailer will stop buying in the next 90 days - "
        "and **is it worth paying to keep them?**"
    )
    with gr.Tab("Score a customer"):
        gr.Markdown(f"Examples - valuable & at risk: `{high_risk}` · loyal: `{loyal}`")
        cid = gr.Number(
            value=high_risk[0] if high_risk else int(SNAP["customer_id"].iloc[0]),
            label="Customer ID",
            precision=0,
        )
        btn = gr.Button("Score", variant="primary")
        out_md = gr.Markdown()
        with gr.Row():
            out_drv = gr.Plot(label="Why? (top drivers, SHAP)")
            out_seq = gr.Plot(label="Monthly revenue history")
        btn.click(score_existing, cid, [out_md, out_drv, out_seq])
    with gr.Tab("What-if"):
        with gr.Row():
            with gr.Column():
                s = [
                    gr.Slider(0, 364, 60, step=1, label=NICE["recency_days"]),
                    gr.Slider(1, 100, 6, step=1, label=NICE["orders_total"]),
                    gr.Slider(0, 10000, 1200, step=50, label=NICE["revenue_365d"]),
                    gr.Slider(0, 5000, 300, step=25, label=NICE["revenue_90d"]),
                    gr.Slider(5, 2000, 250, step=5, label=NICE["avg_order_value"]),
                    gr.Slider(0, 740, 400, step=5, label=NICE["tenure_days"]),
                    gr.Slider(0, 1, 0.0, step=0.01, label=NICE["return_rate"]),
                ]
                wbtn = gr.Button("Predict", variant="primary")
            with gr.Column():
                w_md = gr.Markdown()
                w_plot = gr.Plot()
        wbtn.click(what_if, s, [w_md, w_plot])
    with gr.Tab("Campaign planner"):
        gr.Markdown("Change the business assumptions; the model re-targets every active customer.")
        with gr.Row():
            b = [
                gr.Slider(
                    0.05,
                    0.5,
                    PARAMS["business"]["campaign_success_rate"],
                    step=0.01,
                    label="Campaign success rate",
                ),
                gr.Slider(
                    0,
                    20,
                    PARAMS["business"]["contact_cost"],
                    step=0.5,
                    label="Cost per contact (GBP)",
                ),
                gr.Slider(0.1, 0.6, PARAMS["business"]["gross_margin"], step=0.01, label="Gross margin"),
                gr.Slider(
                    0,
                    0.3,
                    PARAMS["business"]["voucher_cost_rate"],
                    step=0.01,
                    label="Voucher (share of spend)",
                ),
            ]
        pbtn = gr.Button("Plan campaign", variant="primary")
        p_md = gr.Markdown()
        p_tab = gr.Dataframe(label="Top 25 customers to contact")
        p_file = gr.File(label="Full contact list (CSV)")
        pbtn.click(plan_campaign, b, [p_md, p_tab, p_file])
    with gr.Tab("Model card"):
        gr.Markdown(model_card())

if __name__ == "__main__":
    demo.launch()
