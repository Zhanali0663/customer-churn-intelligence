"""Model-quality metrics with bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

Metric = Callable[[NDArray[np.int_], NDArray[np.float64]], float]


def lift_at(y: NDArray[np.int_], p: NDArray[np.float64], frac: float = 0.1) -> float:
    """Churn rate among the top ``frac`` highest-risk customers divided by the base rate."""
    k = max(1, int(len(p) * frac))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean() / max(y.mean(), 1e-12))


def expected_calibration_error(y: NDArray[np.int_], p: NDArray[np.float64], bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


METRICS: dict[str, Metric] = {
    "pr_auc": lambda y, p: float(average_precision_score(y, p)),
    "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
    "brier": lambda y, p: float(brier_score_loss(y, p)),
    "log_loss": lambda y, p: float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
    "lift@10%": lift_at,
    "ece": expected_calibration_error,
}


def classification_report(y_true: ArrayLike, proba: ArrayLike) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    out = {name: fn(y, p) for name, fn in METRICS.items()}
    out["base_rate"] = float(y.mean())
    return out


def bootstrap_ci(
    y_true: ArrayLike,
    proba: ArrayLike,
    metric: Metric,
    iters: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap: ``(point, low, high)``. Resamples rows with replacement."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(iters):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():  # degenerate resample: metric undefined
            continue
        stats.append(metric(y[i], p[i]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return metric(y, p), float(lo), float(hi)


def paired_bootstrap_delta(
    y_true: ArrayLike,
    proba_a: ArrayLike,
    proba_b: ArrayLike,
    metric: Metric,
    iters: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """CI of ``metric(b) - metric(a)`` on the *same* resamples: is model B really better than A?"""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(proba_a, dtype=float)
    b = np.asarray(proba_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(iters):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        deltas.append(metric(y[i], b[i]) - metric(y[i], a[i]))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return metric(y, b) - metric(y, a), float(lo), float(hi)
