"""Ablation: how much does the seasonality feature `cutoff_month` contribute on the test cutoffs?

Re-fits LightGBM on the refit cutoffs with the tuned hyper-parameters, with and without the feature.
Usage: uv run python scripts/ablation_cutoff_month.py
"""

from __future__ import annotations

import json

import lightgbm as lgb
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from churn_intel.config import load_params
from churn_intel.features.build import feature_columns


def main() -> None:
    p = load_params()
    df = pl.read_parquet(p.path(p.features.path)).to_pandas()
    m = json.loads(p.path(p.evaluation.metrics_path).read_text(encoding="utf-8"))["lightgbm"]
    feats = feature_columns(pl.from_pandas(df.head(1)))
    refit, test = df["refit"].to_numpy(bool), (df["split"] == "test").to_numpy()
    out = {}
    for name, cols in {
        "all features": feats,
        "without cutoff_month": [f for f in feats if f != "cutoff_month"],
    }.items():
        booster = lgb.train(
            m["params"],
            lgb.Dataset(df.loc[refit, cols], df.loc[refit, "churn"]),
            num_boost_round=m["refit_rounds"],
        )
        pr = booster.predict(df.loc[test, cols])
        out[name] = {
            "pr_auc": round(average_precision_score(df.loc[test, "churn"], pr), 4),
            "roc_auc": round(roc_auc_score(df.loc[test, "churn"], pr), 4),
        }
    print(json.dumps(out, indent=2))
    (p.path(p.evaluation.metrics_path).parent / "ablation_cutoff_month.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
