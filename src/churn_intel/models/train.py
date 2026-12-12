"""Training stage: fit the model ladder, choose the champion on *validation*, refit, score *test* once.

Protocol (see docs/adr/0002-time-based-validation.md):
1. fit every model on ``split == train`` and compare on ``split == val`` (later cutoffs),
2. pick the champion by validation PR-AUC - the test set has not been looked at yet,
3. refit every model on ``refit`` cutoffs (all label windows closed before the test period),
4. score ``split == test`` exactly once and report it with bootstrap confidence intervals.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from churn_intel.config import Params
from churn_intel.evaluation.metrics import (
    METRICS,
    bootstrap_ci,
    classification_report,
    paired_bootstrap_delta,
)
from churn_intel.features.build import feature_columns
from churn_intel.models import tabular
from churn_intel.models import torch_seq as ts

log = logging.getLogger(__name__)

MODEL_NAMES = ["recency_rule", "logistic_regression", "lightgbm", "gru", "ensemble"]


def _load(params: Params) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = pl.read_parquet(params.path(params.features.path)).to_pandas()
    seq = np.load(params.path(params.features.seq_path))["seq"].astype(np.float32)
    return df, seq, feature_columns(pl.from_pandas(df.head(1)))


def run_training(params: Params) -> dict[str, Any]:
    df, seq, feats = _load(params)
    X = df[feats].astype("float64")
    y = df["churn"].to_numpy(dtype=int)
    m = {
        "train": (df["split"] == "train").to_numpy(),
        "val": (df["split"] == "val").to_numpy(),
        "test": (df["split"] == "test").to_numpy(),
        "refit": df["refit"].to_numpy(dtype=bool),
    }
    sizes = {k: int(v.sum()) for k, v in m.items()}
    log.info("rows per split: %s", sizes)
    cfg, seed = params.train, params.seed
    timings: dict[str, float] = {}
    val_pred: dict[str, np.ndarray] = {}
    test_pred: dict[str, np.ndarray] = {}
    S = X.to_numpy(dtype=np.float32)

    def timed(name: str, fn: Any) -> Any:
        t = time.monotonic()
        out = fn()
        timings[name] = round(time.monotonic() - t, 1)
        return out

    # 1. Rule baseline -------------------------------------------------------------------
    rec = ["recency_days"]
    rule = timed(
        "recency_rule",
        lambda: tabular.recency_baseline().fit(X.loc[m["train"], rec], y[m["train"]]),
    )
    val_pred["recency_rule"] = rule.predict_proba(X.loc[m["val"], rec])[:, 1]

    # 2. Logistic regression -------------------------------------------------------------
    lr = timed(
        "logistic_regression",
        lambda: tabular.logistic_regression().fit(X[m["train"]], y[m["train"]]),
    )
    val_pred["logistic_regression"] = lr.predict_proba(X[m["val"]])[:, 1]

    # 3. LightGBM + Optuna ---------------------------------------------------------------
    tuned = timed(
        "lightgbm_optuna",
        lambda: tabular.tune_lightgbm(
            X[m["train"]],
            y[m["train"]],
            X[m["val"]],
            y[m["val"]],
            cfg.optuna_trials,
            cfg.optuna_timeout_s,
            seed,
        ),
    )
    gbm_val = tabular.fit_lightgbm(X[m["train"]], y[m["train"]], tuned.params, tuned.best_iteration)
    val_pred["lightgbm"] = np.asarray(gbm_val.predict(X[m["val"]]))

    # 4. GRU ---------------------------------------------------------------------------
    gru_val = timed(
        "gru",
        lambda: ts.train_gru(
            S[m["train"]],
            seq[m["train"]],
            y[m["train"]],
            cfg.torch,
            seed,
            S[m["val"]],
            seq[m["val"]],
            y[m["val"]],
            desc="GRU (model selection)",
        ),
    )
    val_pred["gru"] = ts.predict_proba(gru_val.model, S[m["val"]], seq[m["val"]])
    val_pred["ensemble"] = (val_pred["lightgbm"] + val_pred["gru"]) / 2

    val_report = {k: classification_report(y[m["val"]], p) for k, p in val_pred.items()}
    candidates = ["lightgbm", "gru", "ensemble"]
    champion = max(candidates, key=lambda k: val_report[k]["pr_auc"])
    log.info("champion on validation: %s", champion)

    # Refit on every cutoff whose label window closed before the test period ---------------
    R, T = m["refit"], m["test"]
    rule_f = tabular.recency_baseline().fit(X.loc[R, rec], y[R])
    lr_f = tabular.logistic_regression().fit(X[R], y[R])
    # more data -> proportionally more boosting rounds
    rounds = int(tuned.best_iteration * R.sum() / m["train"].sum())
    gbm_f = timed("lightgbm_refit", lambda: tabular.fit_lightgbm(X[R], y[R], tuned.params, rounds))
    gru_f = timed(
        "gru_refit",
        lambda: ts.train_gru(
            S[R], seq[R], y[R], cfg.torch, seed, epochs=gru_val.best_epoch, desc="GRU (final refit)"
        ),
    )
    test_pred["recency_rule"] = rule_f.predict_proba(X.loc[T, rec])[:, 1]
    test_pred["logistic_regression"] = lr_f.predict_proba(X[T])[:, 1]
    test_pred["lightgbm"] = gbm_f.predict(X[T])
    test_pred["gru"] = ts.predict_proba(gru_f.model, S[T], seq[T])
    test_pred["ensemble"] = (test_pred["lightgbm"] + test_pred["gru"]) / 2

    yt = y[T]
    it = params.evaluation.bootstrap_iters
    test_report: dict[str, Any] = {}
    for name, p in test_pred.items():
        rep: dict[str, Any] = classification_report(yt, p)
        for metric in ("pr_auc", "roc_auc"):
            _, lo, hi = bootstrap_ci(yt, p, METRICS[metric], iters=it, seed=seed)
            rep[f"{metric}_ci95"] = [round(lo, 4), round(hi, 4)]
        test_report[name] = rep
    deltas = {
        f"{b}_vs_logistic_regression": dict(
            zip(
                ("delta", "lo", "hi"),
                paired_bootstrap_delta(
                    yt,
                    test_pred["logistic_regression"],
                    test_pred[b],
                    METRICS["pr_auc"],
                    iters=it,
                    seed=seed,
                ),
                strict=True,
            )
        )
        for b in ("lightgbm", "gru", "ensemble")
    }

    # Persist -----------------------------------------------------------------------------
    out_dir = params.path(cfg.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gbm_f.save_model(str(out_dir / "lightgbm.txt"))
    joblib.dump(lr_f, out_dir / "logistic_regression.joblib")
    onnx_path = ts.export_onnx(gru_f.model, S.shape[1], seq.shape[1:], out_dir / "gru.onnx")
    # Export parity: the served graph must reproduce PyTorch on real test rows (odd batch size).
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    idx = np.flatnonzero(T)[:777]
    onnx_logit = sess.run(["logit"], {"static": S[idx], "seq": seq[idx]})[0]
    onnx_p = 1 / (1 + np.exp(-onnx_logit))
    parity = float(np.abs(onnx_p - test_pred["gru"][: len(idx)]).max())
    if parity > 1e-4:
        raise RuntimeError(f"ONNX export diverges from PyTorch: max |dp| = {parity:.2e}")
    timings["onnx_parity_max_abs_diff"] = parity
    feature_meta = {
        "features": feats,
        "seq_shape": list(seq.shape[1:]),
        "champion": champion,
        "trained_on_cutoffs": sorted({str(c) for c in df.loc[R, "cutoff"]}),
        "train_rows": int(R.sum()),
        "feature_medians": {f: float(np.nanmedian(X.loc[R, f])) for f in feats},
    }
    (out_dir / "model_meta.json").write_text(json.dumps(feature_meta, indent=2), encoding="utf-8")

    pred = df.loc[
        T, ["customer_id", "cutoff", "churn", "future_revenue", "recency_days", "revenue_365d"]
    ].copy()
    for k, p in test_pred.items():
        pred[f"p_{k}"] = p
    pred.to_parquet(params.path(Path("data/processed/test_predictions.parquet")), index=False)
    val_df = df.loc[m["val"], ["churn"]].copy()
    for k, p in val_pred.items():
        val_df[f"p_{k}"] = p
    val_df.to_parquet(params.path(Path("data/processed/val_predictions.parquet")), index=False)

    metrics = {
        "rows": sizes,
        "n_features": len(feats),
        "champion": champion,
        "validation": val_report,
        "test": test_report,
        "test_pr_auc_delta_vs_logreg": deltas,
        "lightgbm": {
            "params": tuned.params,
            "best_iteration_val": tuned.best_iteration,
            "refit_rounds": rounds,
            "optuna_trials": len(tuned.trials),
        },
        "gru": {"best_epoch": gru_val.best_epoch, "history": gru_val.history},
        "timings_s": timings,
    }
    mp = params.path(params.evaluation.metrics_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(tuned.trials).to_csv(mp.parent / "optuna_trials.csv", index=False)
    return metrics
