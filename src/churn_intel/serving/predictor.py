"""Inference core shared by the FastAPI service and the Streamlit demo.

Loads only lightweight runtimes: LightGBM's native booster and the GRU as an ONNX graph
(ONNX Runtime) - PyTorch is *not* needed in production.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd

from churn_intel.evaluation.business import Economics, value_at_stake


@dataclass
class Prediction:
    churn_probability: float
    model: str
    expected_value_at_stake: float
    expected_campaign_profit: float
    recommend_contact: bool
    top_drivers: list[dict[str, float | str]]
    warnings: list[str]


class ChurnPredictor:
    def __init__(self, models_dir: Path, economics: Economics) -> None:
        self.meta: dict[str, Any] = json.loads((models_dir / "model_meta.json").read_text("utf-8"))
        self.features: list[str] = self.meta["features"]
        self.seq_shape: tuple[int, int] = tuple(self.meta["seq_shape"])
        self.champion: str = self.meta["champion"]
        self.booster = lgb.Booster(model_file=str(models_dir / "lightgbm.txt"))
        self.onnx = ort.InferenceSession(str(models_dir / "gru.onnx"), providers=["CPUExecutionProvider"])
        self.econ = economics

    # ------------------------------------------------------------------ helpers
    def frame(self, rows: list[dict[str, float | None]]) -> tuple[pd.DataFrame, list[str]]:
        unknown = sorted({k for r in rows for k in r} - set(self.features))
        if unknown:
            raise ValueError(f"unknown features: {unknown}")
        X = pd.DataFrame(rows, columns=self.features).astype(float)
        missing = [f for f in self.features if X[f].isna().all()]
        return X, missing

    def _gru(self, X: pd.DataFrame, seq: np.ndarray) -> np.ndarray:
        logits = self.onnx.run(["logit"], {"static": X.to_numpy(np.float32), "seq": seq.astype(np.float32)})[
            0
        ]
        return np.asarray(1 / (1 + np.exp(-logits)))

    def predict_proba(self, X: pd.DataFrame, seq: np.ndarray | None) -> tuple[np.ndarray, str]:
        p_gbm = np.asarray(self.booster.predict(X), dtype=float)
        if self.champion == "lightgbm" or seq is None:
            return p_gbm, "lightgbm"
        p_gru = self._gru(X, seq)
        if self.champion == "gru":
            return p_gru, "gru"
        return (p_gbm + p_gru) / 2, "ensemble"

    def drivers(self, X: pd.DataFrame, k: int = 5) -> list[list[dict[str, float | str]]]:
        """Top-k TreeSHAP contributions (log-odds) per row, from the LightGBM component."""
        contrib = np.asarray(self.booster.predict(X, pred_contrib=True))[:, :-1]
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(contrib[i]))[:k]
            out.append(
                [
                    {
                        "feature": self.features[j],
                        "value": float(X.iloc[i, j]),
                        "shap": round(float(contrib[i, j]), 4),
                    }
                    for j in order
                ]
            )
        return out

    # ------------------------------------------------------------------ public
    def predict(
        self, rows: list[dict[str, float | None]], sequences: list[list[list[float]]] | None = None
    ) -> list[Prediction]:
        X, missing = self.frame(rows)
        seq = None
        warnings = [f"feature '{f}' missing: imputed by the model" for f in missing]
        if sequences is not None:
            seq = np.log1p(np.clip(np.asarray(sequences, dtype=np.float32), 0, None))
            if seq.shape[1:] != self.seq_shape:
                raise ValueError(f"sequence shape must be [n, {self.seq_shape[0]}, {self.seq_shape[1]}]")
        elif self.champion != "lightgbm":
            warnings.append("no activity sequence given: LightGBM-only fallback")
        p, used = self.predict_proba(X, seq)
        value = value_at_stake(X["revenue_365d"].fillna(0).to_numpy())
        profit = self.econ.expected_profit(p, value)
        drivers = self.drivers(X)
        return [
            Prediction(
                churn_probability=round(float(p[i]), 4),
                model=used,
                expected_value_at_stake=round(float(value[i]), 2),
                expected_campaign_profit=round(float(profit[i]), 2),
                recommend_contact=bool(profit[i] > 0),
                top_drivers=drivers[i],
                warnings=warnings,
            )
            for i in range(len(X))
        ]
