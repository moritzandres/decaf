"""Frozen REVE decoder calibration loss (Equation 5 in the paper)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from braindecode.models import REVE
from torch import Tensor, nn

log = logging.getLogger(__name__)

_ANCHOR_KEY = "to_patch_embedding.0.weight"
_HEAD_PREFIX = "final_layer."


def build_reve(ch_names: Sequence[str], n_times: int) -> nn.Module:
    """Build a braindecode REVE backbone without classification head."""
    model = REVE(
        n_outputs=2,
        n_chans=len(ch_names),
        n_times=n_times,
        chs_info=[{"ch_name": name} for name in ch_names],
    )
    model.final_layer = nn.Identity()
    return model


def _extract_reve_state(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Strip Lightning/wrapper prefixes to match the inner braindecode REVE."""
    anchors = [k for k in state_dict if k.endswith(_ANCHOR_KEY)]
    if len(anchors) != 1:
        raise KeyError(
            f"Expected exactly one '*{_ANCHOR_KEY}' key in checkpoint, found {len(anchors)}."
        )
    prefix = anchors[0][: -len(_ANCHOR_KEY)]
    return {
        k[len(prefix) :]: v
        for k, v in state_dict.items()
        if k.startswith(prefix) and not k[len(prefix) :].startswith(_HEAD_PREFIX)
    }


def load_reve(checkpoint: str | Path, ch_names: Sequence[str], n_times: int) -> nn.Module:
    """Load fine-tuned REVE weights from a calibrator checkpoint."""
    path = Path(checkpoint).expanduser()
    if path.suffix == ".txt" and path.is_file():
        path = Path(path.read_text(encoding="utf-8").strip()).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Calibrator checkpoint not found: {checkpoint}")
    model = build_reve(ch_names, n_times)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(_extract_reve_state(state), strict=True)
    log.info("Loaded frozen REVE calibrator from %s", path)
    return model


class ReveFeatureExtractor(nn.Module):
    """Frozen REVE returning mean-pooled last-layer hidden features ``(B, D)``."""

    def __init__(self, model: nn.Module, feature: str = "pooled") -> None:
        super().__init__()
        if feature not in ("pooled", "tokens"):
            raise ValueError(f"feature must be 'pooled' or 'tokens', got {feature!r}")
        if model.default_pos is None:
            raise ValueError("REVE model has no default channel positions.")
        self.model = model
        self.feature = feature
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> ReveFeatureExtractor:
        return super().train(False)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != self.model.n_chans:
            raise ValueError(f"Expected {self.model.n_chans} channels, got {x.shape[1]}.")
        tokens = self.model(x, return_output=True)[-1]
        return tokens.mean(dim=1) if self.feature == "pooled" else tokens


class DecoderFeatureLoss(nn.Module):
    """Single-trial feature-matching loss ``L_dec`` through a frozen REVE.

    Note on flow time conventions:
        Internally, :class:`~decaf.models.decaf.DeCaFModule` uses ``t = 0`` for
        data and ``t = 1`` for noise (``x_t = (1 - t) * x + t * eps``).
        The paper's flow time is ``t_paper = 1 - t`` (0 noise, 1 data), with
        weight ``w(t_paper) = t_paper`` for ``t_paper >= t_min`` else 0.
        In internal ``t``, this equals ``w(t) = (1 - t)`` for ``t <= 1 - t_min``.
    """

    def __init__(
        self,
        extractor: ReveFeatureExtractor,
        *,
        t_min: float = 0.2,
        distance: str = "mse",
        batch_reduction: str = "batch_mean",
    ) -> None:
        super().__init__()
        if distance not in ("mse", "l1"):
            raise ValueError(f"distance must be 'mse' or 'l1', got {distance!r}")
        if batch_reduction not in ("batch_mean", "weight_mean"):
            raise ValueError(f"batch_reduction must be 'batch_mean' or 'weight_mean', got {batch_reduction!r}")
        self.extractor = extractor
        self.t_min = float(t_min)
        self.t_max = 1.0 - float(t_min)
        self.distance = distance
        self.batch_reduction = batch_reduction
        self.eval()

    @classmethod
    def from_cfg(
        cls,
        loss_cfg: Mapping[str, Any],
        ch_names: Sequence[str],
        n_times: int,
    ) -> DecoderFeatureLoss:
        checkpoint = loss_cfg.get("checkpoint")
        if not checkpoint:
            raise ValueError("flow.loss.decoder.checkpoint must be set when weight_decoder > 0.")
        t_min = float(loss_cfg["t_min"]) if "t_min" in loss_cfg else 1.0 - float(loss_cfg.get("t_max", 0.8))
        model = load_reve(str(checkpoint), ch_names, n_times)
        extractor = ReveFeatureExtractor(model, feature=str(loss_cfg.get("feature", "pooled")))
        return cls(
            extractor,
            t_min=t_min,
            distance=str(loss_cfg.get("distance", "mse")),
            batch_reduction=str(loss_cfg.get("batch_reduction", "batch_mean")),
        )

    def train(self, mode: bool = True) -> DecoderFeatureLoss:
        return super().train(False)

    def forward(
        self,
        x: Tensor,
        x_hat: Tensor,
        t: Tensor,
        keep: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        with torch.inference_mode(False):
            self.to(x_hat.device)
        t_flat = t.reshape(-1).float()
        gate = (t_flat <= self.t_max).to(torch.float32)
        weight = (1.0 - t_flat) * gate
        if keep is not None:
            weight = weight * keep.to(weight.dtype)

        selected = weight > 0
        parts = {
            "decoder_frac": selected.float().mean().detach(),
            "decoder_weight_mean": weight.mean().detach(),
        }
        if not selected.any():
            return x_hat.new_zeros(()), parts

        with torch.no_grad():
            real = self.extractor(x[selected]).float()
        pred = self.extractor(x_hat[selected]).float()
        if self.distance == "l1":
            dist = (pred - real).abs().flatten(1).mean(dim=1)
        else:
            dist = (pred - real).square().flatten(1).mean(dim=1)

        w = weight[selected]
        denom = x.shape[0] if self.batch_reduction == "batch_mean" else w.sum()
        loss = (w * dist).sum() / denom
        return loss, parts
