# Customer Churn Intelligence

[![CI](https://github.com/Zhanali0663/customer-churn-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Zhanali0663/customer-churn-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit-ff4b4b)](https://zhanali0663-customer-churn-intelligence-appstreamlit-app-43otta.streamlit.app/)

**Which customers of an online retailer will stop buying in the next 90 days — and is it worth paying to keep them?**

An end-to-end, production-style ML system built on **~800k real e-commerce transactions**
(UCI Online Retail II). There is no churn column in the data: the label, the leakage-safe
validation, the models, the business decision rule and the serving stack are all built from raw
invoice lines.

> **[▶ Try the live demo](https://zhanali0663-customer-churn-intelligence-appstreamlit-app-43otta.streamlit.app/)**: score any customer, run what-if scenarios and plan a retention
> campaign. The free app sleeps when idle; press the wake-up button and wait a minute.
> Run it locally with `uv run --group demo streamlit run app/streamlit_app.py`

## Results at a glance

| | |
|---|---|
| **Best model (test PR-AUC)** | LightGBM **0.783** [95% CI 0.769–0.795] vs. logistic regression 0.758 and a recency rule 0.712 |
| **Is the gain real?** | paired bootstrap: **+0.025** PR-AUC over logistic regression, 95% CI [+0.015, +0.036] |
| **Business impact (test period)** | profit-based targeting: **+£7.8k** realised campaign profit on 2 months; "contact everyone" **−£125k**; recency rule ≈ £0 |
| **Training cost** | whole model ladder incl. 40 Optuna trials and a PyTorch GRU: **~4 min on a 2-core laptop CPU** |
| **Serving** | FastAPI + LightGBM + ONNX Runtime; no PyTorch in the image; ONNX ↔ PyTorch parity checked at export |

![Profit curve](reports/figures/profit_curve.png)

Full, auto-generated numbers: [`reports/RESULTS.md`](reports/RESULTS.md).

## What makes this more than a notebook

1. **The label is engineered, not given.** Churn = no purchase in the 90 days after a monthly
   cutoff; only customers active in the previous year are scored ([ADR-0001](docs/adr/0001-churn-definition.md)).
   18 cutoffs turn 5.9k customers into 67k realistic scoring events.
2. **No leakage, provably.** Forward-in-time splits with a *purge gap* so no training label window
   overlaps evaluation ([ADR-0002](docs/adr/0002-time-based-validation.md)); a Hypothesis
   property test appends random *future* transactions and asserts that no feature changes.
3. **A model ladder with honest baselines.** Recency rule → logistic regression → LightGBM
   (Optuna, early-stopped on later cutoffs) → **PyTorch GRU** over 12 months of activity + MLP over
   static features (hand-written training loop) → ensemble. Champion chosen on validation; the
   test set is scored once.
4. **Uncertainty, not just point estimates.** Bootstrap CIs, paired bootstrap for model
   comparisons, reliability diagrams and ECE.
5. **A decision in money.** Contact a customer only if
   `p·s·v·m − r·v·((1−p)+p·s) − c > 0`; profit curves, policy comparison and a sensitivity grid
   over the assumptions we had to guess ([ADR-0003](docs/adr/0003-metrics-and-decision.md)).
6. **Production shape.** Typed config (`params.yaml` + Pydantic), DVC pipeline, `uv.lock`,
   FastAPI with Pydantic contracts and health/readiness probes, multi-stage non-root Docker
   image, GitHub Actions (ruff, strict mypy, pytest + coverage, pip-audit, image build + smoke
   test) ([ADR-0004](docs/adr/0004-serving-without-pytorch.md)).

## Findings

| | |
|---|---|
| ![Cohorts](reports/figures/cohort_retention.png) | ![Segments](reports/figures/rfm_segments.png) |
| Only 15–30 % of new customers buy again the next month. (The 2009-12 "cohort" looks loyal because the data starts there: it contains years-old customers — left-censoring.) | **27 % of customers ("Champions") generate 70 % of revenue** — losing them is what the model must prevent. |
| ![PR curves](reports/figures/pr_curves.png) | ![SHAP](reports/figures/shap_summary.png) |
| Every step up the ladder helps; the GRU learns from raw monthly sequences almost as well as LightGBM does from 34 hand-built features. | Seasonality, purchase frequency over 6–12 months and *irregularity* of the buying rhythm drive risk. |
| ![Calibration](reports/figures/calibration.png) | ![Sensitivity](reports/figures/sensitivity.png) |
| Probabilities are usable as probabilities (test ECE 0.02–0.07). | The model never loses money vs. the best naive policy, whatever the campaign economics. |

**Things that did not work / caveats — reported on purpose**
* The ensemble won on validation (PR-AUC 0.831 vs 0.829) but LightGBM alone is marginally better
  on test (0.783 vs 0.780): the difference is inside the noise. The ensemble stays the served
  champion because it was selected *before* looking at test.
* The GRU beats logistic regression only by +0.010 (CI [+0.000, +0.019]): on ~5k customers,
  deep learning does not beat good feature engineering — which is the expected, honest result.
* Seasonality (`cutoff_month`) is the strongest single feature; removing it costs 0.015 PR-AUC
  (`scripts/ablation_cutoff_month.py`) but LightGBM still beats every baseline.
* Validation calibration is worse (ECE 0.13) than test (0.07): the validation windows have a
  higher churn base rate (62 % vs 53 % in training) — label shift that a monthly recalibration job
  would absorb in production.
* The campaign success rate is an assumption; the right next step is an A/B test → uplift model.

## Architecture

```mermaid
flowchart LR
    A[UCI zip<br/>SHA-256 pinned] --> B[clean<br/>Polars + contracts]
    B --> C[(transactions.parquet)]
    C --> D[analytics<br/>DuckDB SQL: cohorts, RFM]
    C --> E[snapshots x18 cutoffs<br/>features + labels + 12x4 sequences]
    E --> F[model ladder<br/>LogReg · LightGBM+Optuna · GRU]
    F --> G[evaluation<br/>bootstrap CI · calibration · SHAP · profit]
    F --> H[artifacts<br/>lightgbm.txt · gru.onnx]
    H --> I[FastAPI + ONNX Runtime<br/>Docker]
    H --> J[Streamlit demo]
```

## Reproduce

```bash
git clone https://github.com/Zhanali0663/customer-churn-intelligence && cd customer-churn-intelligence
uv sync                      # Python 3.11-3.13; everything installs into ./.venv
make pipeline                # download -> clean -> features -> analytics -> train -> report (~6 min CPU)
```

Without `make`: run `uv run churn data|features|analyze|train|package|report` in order, or
`uvx dvc repro` (the stages and their dependencies are declared in [`dvc.yaml`](dvc.yaml)).
All tunable numbers, including the business assumptions, are in [`params.yaml`](params.yaml).

### Serve

```bash
make serve                   # http://localhost:8000/docs
docker compose up --build    # same API in the production image
```

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" \
  -d '{"customers":[{"features":{"recency_days":120,"orders_total":4,"revenue_365d":650}}]}'
curl localhost:8000/customers/12347      # score a customer from the latest snapshot
```

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /ready` | liveness / readiness (Docker `HEALTHCHECK`) |
| `GET /model-info` | champion, features, training cutoffs, test metrics |
| `POST /predict` | 1–1000 customers: probability, value at stake, expected profit, contact decision, top SHAP drivers |
| `GET /customers/{id}` | score a customer from the latest scoring snapshot |

### Quality gates

```bash
make test        # ruff + strict mypy + pytest (unit, property-based, API contract) with coverage
```

## Repository layout

```
src/churn_intel/
  data/          download (checksum) + cleaning rules with an audit report
  features/      snapshot labels, tabular features, GRU sequences (leakage-tested)
  analytics/     DuckDB SQL: cohort retention, RFM segmentation, monthly KPIs
  models/        tabular ladder + Optuna, PyTorch GRU, training protocol, ONNX export
  evaluation/    metrics + bootstrap, business economics, report & figures
  serving/       predictor (LightGBM + ONNX Runtime) and FastAPI app
app/             Streamlit demo
docs/            ADRs, data card, model card
reports/         RESULTS.md, figures, metrics (generated)
tests/           pytest + Hypothesis
```

## Stack

Python · Polars · DuckDB · pandas · scikit-learn · LightGBM · Optuna · PyTorch · ONNX Runtime ·
SHAP · FastAPI · Pydantic · Streamlit · Docker · GitHub Actions · DVC · uv · ruff · mypy · pytest · Hypothesis

## Data & license

Data: *Online Retail II*, D. Chen, UCI Machine Learning Repository, CC BY 4.0 — see the
[data card](docs/DATA_CARD.md). Code: MIT. Model details and limitations: [model card](docs/MODEL_CARD.md).
Русская версия: [README.ru.md](README.ru.md).
