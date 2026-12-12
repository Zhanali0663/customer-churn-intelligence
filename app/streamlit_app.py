"""Streamlit demo: score customers, run what-if scenarios, plan a retention campaign.

Live: https://zhanali0663-customer-churn-intelligence-appstreamlit-app-43otta.streamlit.app/
Run locally with `uv run --group demo streamlit run app/streamlit_app.py`.
Streamlit Community Cloud installs `app/requirements.txt`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from churn_intel.evaluation.business import Economics, value_at_stake  # noqa: E402
from churn_intel.serving.predictor import ChurnPredictor  # noqa: E402

MODELS = ROOT / "models"
REPO_URL = "https://github.com/Zhanali0663/customer-churn-intelligence"
ASOF = "2011-12-10"  # the day after the data ends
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
    "cutoff_month": "Month of scoring",
}


@st.cache_resource(show_spinner="Loading models and scoring customers...")
def load() -> tuple[ChurnPredictor, pd.DataFrame, np.ndarray, dict[str, Any], dict[str, Any]]:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    b = params["business"]
    econ = Economics(b["gross_margin"], b["campaign_success_rate"], b["contact_cost"], b["voucher_cost_rate"])
    pred = ChurnPredictor(MODELS, econ)
    snap = pd.read_parquet(MODELS / "latest_snapshot.parquet").reset_index(drop=True)
    seq = np.load(MODELS / "latest_sequences.npz")["seq"]
    snap["p_churn"], _ = pred.predict_proba(snap[pred.features].astype(float), np.asarray(seq, np.float32))
    snap["value_at_stake"] = value_at_stake(snap["revenue_365d"].to_numpy())
    metrics = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    return pred, snap, seq, metrics, b


def drivers_plot(drivers: list[dict[str, Any]]) -> plt.Figure:
    d = pd.DataFrame(drivers).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = [f"{NICE.get(f, f)} = {v:,.1f}" for f, v in zip(d["feature"], d["value"], strict=True)]
    ax.barh(labels, d["shap"], color=[ORANGE if s > 0 else BLUE for s in d["shap"]], height=0.55)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Contribution to churn risk (log-odds)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def revenue_plot(seq_log: np.ndarray) -> plt.Figure:
    rev = np.expm1(seq_log[:, 0])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(range(-len(rev) + 1, 1), rev, color=GREEN, width=0.7)
    ax.set_xlabel("Months before today (0 = last 30 days)")
    ax.set_ylabel("Revenue (GBP)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def gbp(x: float, digits: int = 0) -> str:
    return f"{'-' if x < 0 else ''}£{abs(x):,.{digits}f}"


def show_figure(fig: plt.Figure) -> None:
    st.pyplot(fig)
    plt.close(fig)


def show_verdict(p: dict[str, Any]) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn risk (next 90 days)", f"{p['churn_probability']:.0%}")
    c2.metric("Value at stake", f"£{p['expected_value_at_stake']:,.0f}")
    c3.metric("Expected profit of an offer", gbp(p["expected_campaign_profit"], 2))
    if p["recommend_contact"]:
        st.success("**Contact** this customer with a retention offer.")
    else:
        st.info("**Do not contact**: the offer is not worth its cost.")
    st.caption(f"Model: {p['model']}. " + " ".join(p["warnings"][:2]))


st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📉", layout="wide")
PRED, SNAP, SEQ, METRICS, BUSINESS = load()

st.title("Customer Churn Intelligence")
st.markdown(
    "Which customers of an online retailer will stop buying in the next 90 days, "
    f"and **is it worth paying to keep them?** · [Source code]({REPO_URL})"
)
score_tab, whatif_tab, campaign_tab, card_tab = st.tabs(
    ["Score a customer", "What-if", "Campaign planner", "Model card"]
)

with score_tab:
    # showcase ordinary accounts: skip those whose history is dominated by returns
    typical = (SNAP["p_churn"] > 0.5) & (SNAP["return_rate"] < 0.05) & (SNAP["orders_total"] >= 3)
    at_risk = SNAP[typical].nlargest(5, "value_at_stake")["customer_id"].tolist()
    loyal = SNAP.nsmallest(3, "p_churn")["customer_id"].tolist()
    options = [int(c) for c in (*at_risk, *loyal)]
    options += sorted(set(SNAP["customer_id"].astype(int)) - set(options))
    cid = st.selectbox(
        "Customer ID (type to search)",
        options,
        help="The first five are valuable and at risk, the next three are loyal.",
    )
    i = int(np.flatnonzero(SNAP["customer_id"] == cid)[0])
    row = SNAP.loc[i, PRED.features].astype(float).to_dict()
    record = {str(k): None if v != v else float(v) for k, v in row.items()}  # NaN -> None
    result = asdict(PRED.predict([record], np.expm1(SEQ[i : i + 1]).tolist())[0])
    show_verdict(result)
    left, right = st.columns(2)
    with left:
        st.subheader("Why? Top drivers (SHAP)")
        show_figure(drivers_plot(result["top_drivers"]))
        st.caption("Orange raises the risk, blue lowers it.")
    with right:
        st.subheader("Monthly revenue history")
        show_figure(revenue_plot(SEQ[i]))

with whatif_tab:
    inputs, output = st.columns([1, 2])
    with inputs:
        recency = st.slider(NICE["recency_days"], 0, 364, 60)
        orders = st.slider(NICE["orders_total"], 1, 100, 6)
        rev365 = st.slider(NICE["revenue_365d"], 0, 10000, 1200, step=50)
        rev90 = st.slider(NICE["revenue_90d"], 0, 5000, 300, step=25)
        aov = st.slider(NICE["avg_order_value"], 5, 2000, 250, step=5)
        tenure = st.slider(NICE["tenure_days"], 0, 740, 400, step=5)
        returns = st.slider(NICE["return_rate"], 0.0, 1.0, 0.0, step=0.01)
    with output:
        # start from the typical active customer, then override what the sliders control
        features = {k: float(v) for k, v in SNAP[PRED.features].median().items()}
        recent = recency < 180
        features |= {
            "cutoff_month": int(ASOF[5:7]),
            "orders_180d": max(1, orders // 2) if recent else 0,
            "revenue_180d": max(rev90, rev365 / 2) if recent else 0,
            "recency_days": recency,
            "orders_total": orders,
            "orders_365d": orders,
            "revenue_365d": rev365,
            "revenue_90d": rev90,
            "revenue_total": max(rev365, rev90),
            "avg_order_value": aov,
            "tenure_days": tenure,
            "return_rate": returns,
        }
        scenario = asdict(PRED.predict([features])[0])
        show_verdict(scenario)
        show_figure(drivers_plot(scenario["top_drivers"]))

with campaign_tab:
    st.markdown("Change the business assumptions; the model re-targets every active customer.")
    c1, c2, c3, c4 = st.columns(4)
    success = c1.slider("Campaign success rate", 0.05, 0.5, float(BUSINESS["campaign_success_rate"]), 0.01)
    cost = c2.slider("Cost per contact (GBP)", 0.0, 20.0, float(BUSINESS["contact_cost"]), 0.5)
    margin = c3.slider("Gross margin", 0.1, 0.6, float(BUSINESS["gross_margin"]), 0.01)
    voucher = c4.slider("Voucher (share of spend)", 0.0, 0.3, float(BUSINESS["voucher_cost_rate"]), 0.01)
    profit = Economics(margin, success, cost, voucher).expected_profit(
        SNAP["p_churn"], SNAP["value_at_stake"]
    )
    selected = profit > 0
    m1, m2, m3 = st.columns(3)
    m1.metric("Customers to contact", f"{selected.sum():,} of {len(SNAP):,}")
    m2.metric("Expected campaign profit", gbp(profit[selected].sum()))
    m3.metric("If you contacted everyone", gbp(profit.sum()))
    targets = (
        SNAP.assign(expected_profit=profit)[selected]
        .sort_values("expected_profit", ascending=False)[
            ["customer_id", "p_churn", "value_at_stake", "expected_profit", "recency_days", "orders_total"]
        ]
        .round({"p_churn": 3, "value_at_stake": 0, "expected_profit": 2, "recency_days": 0})
    )
    st.dataframe(targets.head(25), hide_index=True)
    st.download_button("Download the full contact list (CSV)", targets.to_csv(index=False), "campaign.csv")

with card_tab:
    champion = METRICS["champion"]
    st.markdown(
        "Trained on ~1M real transaction lines of a UK online retailer (UCI Online Retail II, 2009-2011). "
        "Churn = no purchase in the next 90 days. Features use only data before each monthly cutoff, "
        f"and models are validated strictly forward in time. Customers are scored as of **{ASOF}**."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": name + (" (champion)" if name == champion else ""),
                    "Test PR-AUC": round(r["pr_auc"], 3),
                    "95% CI": "{:.3f} - {:.3f}".format(*r["pr_auc_ci95"]),
                    "ROC-AUC": round(r["roc_auc"], 3),
                    "Brier": round(r["brier"], 3),
                }
                for name, r in METRICS["test"].items()
            ]
        ),
        hide_index=True,
    )
