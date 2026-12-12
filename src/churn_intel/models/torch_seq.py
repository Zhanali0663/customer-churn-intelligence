"""Sequence model: a GRU reads the customer's last 12 months of activity, an MLP reads the static
features, and a small head fuses both into a churn logit.

All preprocessing (NaN imputation, signed-log, standardisation) lives *inside* the module as buffers,
so the exported ONNX graph takes raw features and nothing can drift between training and serving.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from tqdm.auto import tqdm

from churn_intel.config import TorchCfg

log = logging.getLogger(__name__)


class ChurnGRU(nn.Module):
    def __init__(
        self,
        static_median: np.ndarray,
        static_mean: np.ndarray,
        static_std: np.ndarray,
        seq_mean: np.ndarray,
        seq_std: np.ndarray,
        hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        f32 = torch.float32
        self.register_buffer("s_med", torch.tensor(static_median, dtype=f32))
        self.register_buffer("s_mu", torch.tensor(static_mean, dtype=f32))
        self.register_buffer("s_sd", torch.tensor(static_std, dtype=f32))
        self.register_buffer("q_mu", torch.tensor(seq_mean, dtype=f32))
        self.register_buffer("q_sd", torch.tensor(seq_std, dtype=f32))
        n_static, n_channels = len(static_median), len(seq_mean)
        self.gru = nn.GRU(n_channels, hidden, batch_first=True)
        self.static_net = nn.Sequential(
            nn.Linear(n_static, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, static: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        x = torch.where(torch.isnan(static), self.s_med, static)
        x = torch.sign(x) * torch.log1p(torch.abs(x))
        x = (x - self.s_mu) / self.s_sd
        q = (seq - self.q_mu) / self.q_sd
        _, h = self.gru(q)  # h: [1, batch, hidden] = summary of the whole sequence
        z = torch.cat([h[-1], self.static_net(x)], dim=1)
        return self.head(z).squeeze(1)


def _stats(static: np.ndarray, seq: np.ndarray) -> dict[str, np.ndarray]:
    med = np.nanmedian(static, axis=0)
    filled = np.where(np.isnan(static), med, static)
    logged = np.sign(filled) * np.log1p(np.abs(filled))
    flat = seq.reshape(-1, seq.shape[-1])
    return {
        "static_median": np.nan_to_num(med),
        "static_mean": logged.mean(axis=0),
        "static_std": logged.std(axis=0) + 1e-6,
        "seq_mean": flat.mean(axis=0),
        "seq_std": flat.std(axis=0) + 1e-6,
    }


@dataclass
class TrainResult:
    model: ChurnGRU
    best_epoch: int
    best_val_pr_auc: float | None
    history: list[dict[str, float]]
    seconds: float


@torch.no_grad()
def predict_proba(model: ChurnGRU, static: np.ndarray, seq: np.ndarray, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(static), bs):
        logits = model(torch.from_numpy(static[i : i + bs]), torch.from_numpy(seq[i : i + bs]))
        out.append(torch.sigmoid(logits).numpy())
    return np.concatenate(out).astype(float)


def train_gru(
    static_tr: np.ndarray,
    seq_tr: np.ndarray,
    y_tr: np.ndarray,
    cfg: TorchCfg,
    seed: int,
    static_val: np.ndarray | None = None,
    seq_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int | None = None,
    desc: str = "GRU",
) -> TrainResult:
    """Hand-written training loop: AdamW, cosine LR, grad clipping, early stopping on val PR-AUC.

    The progress bar spans *all* planned batches, so it shows overall % done and time remaining.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    static_tr = static_tr.astype(np.float32)
    seq_tr = seq_tr.astype(np.float32)
    model = ChurnGRU(**_stats(static_tr, seq_tr), hidden=cfg.hidden, dropout=cfg.dropout)
    n_epochs = epochs or cfg.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(y_tr)
    batches = (n + cfg.batch_size - 1) // cfg.batch_size
    has_val = static_val is not None and seq_val is not None and y_val is not None
    best_score, best_epoch, best_state, bad = -np.inf, n_epochs, None, 0
    history: list[dict[str, float]] = []
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    x_s, x_q = torch.from_numpy(static_tr), torch.from_numpy(seq_tr)
    y_t = torch.from_numpy(y_tr.astype(np.float32))

    with tqdm(total=n_epochs * batches, desc=desc, unit="batch") as bar:
        for epoch in range(1, n_epochs + 1):
            model.train()
            perm = torch.from_numpy(rng.permutation(n))
            total = 0.0
            for b in range(batches):
                idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]
                opt.zero_grad()
                loss = loss_fn(model(x_s[idx], x_q[idx]), y_t[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss) * len(idx)
                bar.update(1)
            sched.step()
            row = {"epoch": epoch, "train_loss": total / n}
            if has_val:
                p = predict_proba(model, static_val.astype(np.float32), seq_val.astype(np.float32))  # type: ignore[union-attr]
                score = float(average_precision_score(y_val, p))
                row["val_pr_auc"] = score
                if score > best_score:
                    best_score, best_epoch, bad = score, epoch, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
            history.append(row)
            bar.set_postfix(
                epoch=epoch,
                loss=f"{row['train_loss']:.4f}",
                val=f"{row.get('val_pr_auc', float('nan')):.4f}",
            )
            if has_val and bad >= cfg.patience:
                bar.write(f"early stopping at epoch {epoch} (best {best_epoch})")
                bar.total = bar.n  # finish the bar honestly instead of leaving it at 60 %
                bar.refresh()
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(
        model=model,
        best_epoch=best_epoch,
        best_val_pr_auc=best_score if has_val else None,
        history=history,
        seconds=time.monotonic() - t0,
    )


def export_onnx(model: ChurnGRU, n_static: int, seq_shape: tuple[int, int], path: Path) -> Path:
    """Export with a dynamic batch axis; preprocessing buffers are baked into the graph."""
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    static = torch.zeros(2, n_static)
    seq = torch.zeros(2, *seq_shape)
    torch.onnx.export(
        model,
        (static, seq),
        str(path),
        input_names=["static", "seq"],
        output_names=["logit"],
        dynamic_axes={"static": {0: "batch"}, "seq": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    return path
