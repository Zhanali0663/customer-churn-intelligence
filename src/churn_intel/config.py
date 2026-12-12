"""Typed project configuration loaded from ``params.yaml``.

Every stage reads its numbers from here, so a reviewer can see *all* assumptions in one file and
DVC can re-run exactly the stages whose parameters changed.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


class DataCfg(BaseModel):
    url: str
    sha256: str | None = None
    raw_zip: Path
    transactions: Path
    cleaning_report: Path


class LabelCfg(BaseModel):
    horizon_days: int = Field(gt=0)
    max_recency_days: int = Field(gt=0)
    first_cutoff: date
    last_cutoff: date

    @model_validator(mode="after")
    def _ordered(self) -> LabelCfg:
        if self.first_cutoff >= self.last_cutoff:
            raise ValueError("first_cutoff must precede last_cutoff")
        return self


class SplitCfg(BaseModel):
    val_cutoffs: list[date]
    test_cutoffs: list[date]

    @model_validator(mode="after")
    def _val_before_test(self) -> SplitCfg:
        if max(self.val_cutoffs) >= min(self.test_cutoffs):
            raise ValueError("validation cutoffs must precede test cutoffs")
        return self


class FeatureCfg(BaseModel):
    windows_days: list[int]
    seq_months: int = Field(gt=0)
    path: Path
    seq_path: Path


class TorchCfg(BaseModel):
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    hidden: int
    dropout: float
    patience: int


class TrainCfg(BaseModel):
    optuna_trials: int
    optuna_timeout_s: int
    torch: TorchCfg
    models_dir: Path


class BusinessCfg(BaseModel):
    gross_margin: float = Field(gt=0, le=1)
    campaign_success_rate: float = Field(gt=0, le=1)
    contact_cost: float = Field(ge=0)
    voucher_cost_rate: float = Field(ge=0, lt=1)


class EvalCfg(BaseModel):
    bootstrap_iters: int
    metrics_path: Path
    figures_dir: Path


class Params(BaseModel):
    seed: int
    data: DataCfg
    labels: LabelCfg
    split: SplitCfg
    features: FeatureCfg
    train: TrainCfg
    business: BusinessCfg
    evaluation: EvalCfg

    def path(self, p: Path) -> Path:
        """Resolve a repo-relative path against the project root."""
        return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=1)
def load_params(path: Path | None = None) -> Params:
    with (path or ROOT / "params.yaml").open(encoding="utf-8") as fh:
        return Params.model_validate(yaml.safe_load(fh))
