"""Retrieval evaluation (TRTR, TRTS, TSTR) with output embedding averaging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from scipy.stats import wilcoxon
from torch import Tensor

AVERAGING_LEVELS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 80)
_TOP_K = 5


@dataclass(frozen=True)
class Predictions:
    """Collected test predictions and stimulus/subject identifiers."""

    y_pred: Tensor
    y_true: Tensor
    filepath: list[str]
    subject: list[str]


class PredictionCollector(pl.Callback):
    """Lightning callback collecting predicted and target embeddings during ``test()``."""

    def __init__(self) -> None:
        self._y_pred: list[Tensor] = []
        self._y_true: list[Tensor] = []
        self._filepath: list[str] = []
        self._subject: list[str] = []

    def on_test_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._y_pred.clear()
        self._y_true.clear()
        self._filepath.clear()
        self._subject.clear()

    def on_test_batch_end(  # noqa: PLR0913, PLR0917
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,  # noqa: ANN401
        batch: Any,  # noqa: ANN401
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        y_pred, y_true = outputs
        self._y_pred.append(y_pred.detach().cpu())
        self._y_true.append(y_true.detach().cpu())
        self._filepath.extend(str(s) for s in batch["filepath"])
        self._subject.extend(str(s) for s in batch["subject_id"])

    def predictions(self) -> Predictions:
        if not self._y_pred:
            raise RuntimeError("No test predictions collected.")
        return Predictions(
            y_pred=torch.cat(self._y_pred, dim=0),
            y_true=torch.cat(self._y_true, dim=0),
            filepath=list(self._filepath),
            subject=list(self._subject),
        )


def _cosine_similarity_norm_y(x: Tensor, y: Tensor, eps: float = 1e-15) -> Tensor:
    """Similarity ``x @ (y / ||y||)^T`` (invariant to ``||x||`` row-wise)."""
    inv_norms = 1.0 / (eps + y.norm(dim=1, p=2))
    return torch.einsum("bc,oc,o->bo", x.float(), y.float(), inv_norms)


def _ranks_from_scores(
    scores: Tensor, true_scores: Tensor, gallery_size: int | None = None
) -> Tensor:
    """0-based average-tie-broken ranks."""
    ranks_gt = (scores > true_scores).nansum(dim=1)
    ranks_ge = (scores >= true_scores).nansum(dim=1) - 1
    ranks = (ranks_gt + ranks_ge) / 2.0
    ranks[ranks < 0] = scores.shape[1] // 2
    if gallery_size is not None:
        ranks = ranks / gallery_size
    return ranks


def batch_topk_accuracy(y_pred: Tensor, y_true: Tensor, k: int = 5) -> Tensor:
    """In-batch top-k retrieval accuracy used for validation early stopping."""
    scores = _cosine_similarity_norm_y(y_pred, y_true)
    true_scores = torch.diag(scores)[:, None]
    ranks = _ranks_from_scores(scores, true_scores)
    return (ranks < k).float().mean()


def _aggregate_gallery(y_true: Tensor, labels: Sequence[str]) -> tuple[Tensor, list[str]]:
    groups: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        groups.setdefault(label, []).append(idx)
    gallery_labels = list(groups.keys())
    gallery = torch.stack([y_true[groups[lbl]].mean(dim=0) for lbl in gallery_labels], dim=0)
    return gallery, gallery_labels


def _chunk_queries(preds: Predictions, k: int) -> tuple[Tensor, list[str]]:
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, key in enumerate(zip(preds.subject, preds.filepath, strict=True)):
        groups.setdefault(key, []).append(idx)
    queries: list[Tensor] = []
    labels: list[str] = []
    for (_subj, fp), indices in groups.items():
        for start in range(0, len(indices) - k + 1, k):
            chunk = indices[start : start + k]
            queries.append(preds.y_pred[chunk].mean(dim=0))
            labels.append(fp)
    if not queries:
        raise ValueError(f"No stimulus group has {k} repetitions.")
    return torch.stack(queries, dim=0), labels


def retrieval_scores(
    preds: Predictions,
    levels: Sequence[int] = AVERAGING_LEVELS,
) -> dict[int, tuple[float, float]]:
    """Score top-5 accuracy (in [0, 1]) and mean rank (in [0, gallery_size)) for each ``k``."""
    gallery, gallery_labels = _aggregate_gallery(preds.y_true, preds.filepath)
    label_to_idx = {lbl: i for i, lbl in enumerate(gallery_labels)}
    out: dict[int, tuple[float, float]] = {}
    for k in levels:
        queries, query_labels = _chunk_queries(preds, k)
        scores = _cosine_similarity_norm_y(queries, gallery)
        true_inds = torch.tensor([label_to_idx[lbl] for lbl in query_labels], dtype=torch.long)[:, None]
        true_scores = torch.take_along_dim(scores, true_inds, dim=1)
        ranks = _ranks_from_scores(scores, true_scores)
        top5 = float((ranks < _TOP_K).float().mean())
        mean_rank = float(ranks.mean())
        out[int(k)] = (top5, mean_rank)
    return out


def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str = "cuda",
) -> Predictions:
    """Run forward pass on ``loader`` without Lightning trainer overhead."""
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = model.to(device).eval()
    y_preds: list[Tensor] = []
    y_trues: list[Tensor] = []
    filepaths: list[str] = []
    subjects: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            pred = model(batch["eeg"].to(device))
            y_preds.append(pred.detach().cpu())
            y_trues.append(batch["cond"].detach().cpu())
            filepaths.extend(str(s) for s in batch["filepath"])
            subjects.extend(str(s) for s in batch["subject_id"])
    return Predictions(
        y_pred=torch.cat(y_preds, dim=0),
        y_true=torch.cat(y_trues, dim=0),
        filepath=filepaths,
        subject=subjects,
    )


def wilcoxon_paired_test(values_a: Sequence[float], values_b: Sequence[float]) -> float:
    """Exact two-sided paired Wilcoxon signed-rank p-value across subjects."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if np.allclose(a, b):
        return 1.0
    return float(wilcoxon(a, b, alternative="two-sided", method="exact").pvalue)
