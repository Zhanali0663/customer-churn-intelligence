"""Tabular models of increasing capacity: recency rule -> logistic regression -> tuned LightGBM."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from tqdm.auto import tqdm

log = logging.getLogger(__name__)


def signed_log1p(x: Any) -> Any:
    """Compress heavy-tailed money/count features while keeping their sign."""
    return np.sign(x) * np.log1p(np.abs(x))


def recency_baseline() -> Pipeline:
    """What a business does without ML: 'the longer since the last order, the likelier they left'."""
    return make_pipeline(FunctionTransformer(signed_log1p), LogisticRegression(max_iter=1000))


def logistic_regression(C: float = 0.5) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        FunctionTransformer(signed_log1p),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000),
    )


BASE_LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "average_precision",
    "verbosity": -1,
    "num_threads": 2,
    "deterministic": True,
    "force_row_wise": True,
}


@dataclass
class TunedLGBM:
    params: dict[str, Any]
    best_iteration: int
    val_pr_auc: float
    trials: list[dict[str, Any]] = field(default_factory=list)


def tune_lightgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
    timeout_s: int,
    seed: int,
) -> TunedLGBM:
    """Optuna TPE search, early-stopped on the *time-forward* validation cutoffs."""
    d_tr = lgb.Dataset(X_tr, y_tr, free_raw_data=False)
    d_val = lgb.Dataset(X_val, y_val, reference=d_tr, free_raw_data=False)
    best_iters: dict[int, int] = {}

    def objective(trial: optuna.Trial) -> float:
        params = {
            **BASE_LGB_PARAMS,
            "seed": seed,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        }
        booster = lgb.train(
            params,
            d_tr,
            num_boost_round=2000,
            valid_sets=[d_val],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_iters[trial.number] = booster.best_iteration
        return float(average_precision_score(y_val, booster.predict(X_val)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    start = time.monotonic()
    with tqdm(total=n_trials, desc="Optuna LightGBM", unit="trial") as bar:

        def _tick(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            bar.update(1)
            bar.set_postfix(best_pr_auc=f"{study.best_value:.4f}")

        study.optimize(objective, n_trials=n_trials, timeout=timeout_s, callbacks=[_tick])
    log.info("optuna: %d trials in %.0fs", len(study.trials), time.monotonic() - start)
    best = study.best_trial
    return TunedLGBM(
        params={**BASE_LGB_PARAMS, "seed": seed, "bagging_freq": 1, **best.params},
        best_iteration=best_iters[best.number],
        val_pr_auc=float(best.value or 0.0),
        trials=[
            {"number": t.number, "value": t.value, **t.params} for t in study.trials if t.value is not None
        ],
    )


def fit_lightgbm(X: pd.DataFrame, y: np.ndarray, params: dict[str, Any], n_rounds: int) -> lgb.Booster:
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=n_rounds)
