"""EEG-to-image decoders (LaBraM for evaluation/augmentation/recon; REVE for calibration)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from braindecode.models import REVE, Labram
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from torch import Tensor, nn

from decaf.channels import CH_NAMES
from decaf.evaluation.retrieval import batch_topk_accuracy


class ClipLoss(nn.Module):
    """Contrastive loss aligning EEG embeddings to image embeddings."""

    def __init__(
        self,
        norm_kind: str | None = "y",
        temperature: bool = False,
        symmetric: bool = False,
    ) -> None:
        super().__init__()
        self.norm_kind = norm_kind
        self.temperature = (
            nn.Parameter(torch.tensor(1.0 / 0.07).log())
            if temperature
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.symmetric = symmetric

    @staticmethod
    def _compute_similarity(x: Tensor, y: Tensor, norm: str | None, eps: float = 1e-15) -> Tensor:
        if norm is None:
            eq, inv_norms = "b", torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
        elif norm == "x":
            eq, inv_norms = "b", 1.0 / (eps + x.norm(dim=1, p=2))
        elif norm == "y":
            eq, inv_norms = "o", 1.0 / (eps + y.norm(dim=1, p=2))
        elif norm == "xy":
            eq = "bo"
            inv_norms = 1.0 / (eps + torch.outer(x.norm(dim=1, p=2), y.norm(dim=1, p=2)))
        else:
            raise ValueError(f"Unknown norm_kind={norm!r}")
        return torch.einsum(f"bc,oc,{eq}->bo", x, y, inv_norms)

    def forward(self, estimate: Tensor, candidate: Tensor) -> Tensor:
        scores = self._compute_similarity(estimate, candidate, self.norm_kind) * self.temperature.exp()
        target = torch.arange(len(scores), device=estimate.device)
        loss_e = F.cross_entropy(scores, target)
        if not self.symmetric:
            return loss_e
        loss_c = F.cross_entropy(scores.transpose(1, 0), target)
        return 0.5 * (loss_e + loss_c)


def _adapt_labram_temporal(model: nn.Module, n_times: int) -> None:
    """Truncate/interpolate pretrained LaBraM temporal embedding for ``n_times``."""
    patch_size = int(model.patch_size)
    n_patches = n_times // patch_size
    if n_patches < 1 or n_times % patch_size != 0:
        raise ValueError(f"n_times={n_times} must be a multiple of LaBraM patch_size={patch_size}.")
    patch_first = model.patch_embed[0]
    pretrained_patches = int(patch_first.n_patchs)
    if n_patches == pretrained_patches:
        return
    if hasattr(model, "temporal_embedding"):
        old_emb = model.temporal_embedding.data
        if n_patches < pretrained_patches:
            model.temporal_embedding = nn.Parameter(old_emb[:, : n_patches + 1, :])
        else:
            cls_tok = old_emb[:, :1, :]
            patch_tok = F.interpolate(
                old_emb[:, 1:, :].permute(0, 2, 1),
                size=n_patches,
                mode="linear",
                align_corners=False,
            ).permute(0, 2, 1)
            model.temporal_embedding = nn.Parameter(torch.cat([cls_tok, patch_tok], dim=1))
    model._n_times = n_times
    model.n_path = n_patches
    patch_first.n_patchs = n_patches
    patch_first.n_times = n_times


class LabramDecoder(nn.Module):
    """Pretrained LaBraM backbone + mean pooling + linear projection head."""

    def __init__(
        self,
        output_dim: int,
        *,
        ch_names: Sequence[str] = CH_NAMES,
        n_times: int = 200,
        pretrained_name: str = "braindecode/labram-pretrained",
    ) -> None:
        super().__init__()
        labram_upper = {ch.upper(): ch for ch in LABRAM_CHANNEL_ORDER}
        self.labram_ch_names: list[str] = []
        keep_idx: list[int] = []
        for idx, name in enumerate(ch_names):
            canonical = labram_upper.get(name.upper())
            if canonical is not None:
                self.labram_ch_names.append(canonical)
                keep_idx.append(idx)
        if len(keep_idx) != len(ch_names):
            raise ValueError("Some channel names were not found in LABRAM_CHANNEL_ORDER.")

        self.backbone = Labram.from_pretrained(
            pretrained_name, n_times=3000, n_chans=128, n_outputs=0, use_mean_pooling=False
        )
        _adapt_labram_temporal(self.backbone, n_times)
        with torch.no_grad():
            dummy = torch.zeros(1, len(self.labram_ch_names), n_times)
            out = self.backbone(dummy, ch_names=self.labram_ch_names, return_all_tokens=True)
        embed_dim = int(out.shape[-1])
        self.probe = nn.Linear(embed_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.backbone(x, ch_names=self.labram_ch_names, return_all_tokens=True)
        return self.probe(tokens.mean(dim=1))


class ReveDecoder(nn.Module):
    """Pretrained REVE backbone + mean pooling + linear projection head."""

    def __init__(
        self,
        output_dim: int,
        *,
        ch_names: Sequence[str] = CH_NAMES,
        n_times: int = 200,
        pretrained_name: str = "brain-bzh/reve-base",
    ) -> None:
        super().__init__()
        self.backbone = REVE.from_pretrained(
            pretrained_name,
            n_outputs=2,
            n_chans=len(ch_names),
            n_times=n_times,
            chs_info=[{"ch_name": c} for c in ch_names],
        )
        self.backbone.final_layer = nn.Identity()
        with torch.no_grad():
            dummy = torch.zeros(1, len(ch_names), n_times)
            tokens = self.backbone(dummy, return_output=True)[-1]
        embed_dim = int(tokens.shape[-1])
        self.probe = nn.Linear(embed_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.backbone(x, return_output=True)[-1]
        return self.probe(tokens.mean(dim=1))


class DecoderModule(L.LightningModule):
    """Lightning module for training LaBraM/REVE retrieval or MSE decoders."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg

        backbone_name = str(cfg["backbone"])
        output_dim = int(cfg["output_dim"])
        pretrained = str(cfg["pretrained_name"])
        n_times = int(cfg.get("n_times", 200))

        if backbone_name == "labram":
            self.model: nn.Module = LabramDecoder(
                output_dim, n_times=n_times, pretrained_name=pretrained
            )
        elif backbone_name == "reve":
            self.model = ReveDecoder(
                output_dim, n_times=n_times, pretrained_name=pretrained
            )
        else:
            raise ValueError(f"Unknown decoder backbone {backbone_name!r}")

        loss_name = str(cfg.get("loss", "clip"))
        self.loss_name = loss_name
        if loss_name == "clip":
            self.loss_fn: nn.Module = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
        elif loss_name == "mse":
            self.loss_fn = nn.MSELoss(reduction="mean")
        else:
            raise ValueError(f"Unknown loss {loss_name!r}")

    def forward(self, eeg: Tensor) -> Tensor:
        return self.model(eeg)

    def _shared_step(self, batch: dict[str, Any], stage: str) -> tuple[Tensor, Tensor, Tensor]:
        y_pred = self(batch["eeg"])
        y_true = batch["cond"]
        loss = self.loss_fn(y_pred, y_true)
        batch_size = y_true.shape[0]
        self.log(
            f"{stage}/loss",
            loss,
            on_step=(stage == "train"),
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        if stage in ("val", "test") and self.loss_name == "clip":
            top5 = batch_topk_accuracy(y_pred, y_true, k=5)
            self.log(
                f"{stage}/batch_top5_acc",
                top5,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
                sync_dist=True,
            )
        return loss, y_pred, y_true

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        loss, _, _ = self._shared_step(batch, "train")
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> tuple[Tensor, Tensor]:
        _, y_pred, y_true = self._shared_step(batch, "val")
        return y_pred, y_true

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> tuple[Tensor, Tensor]:
        _, y_pred, y_true = self._shared_step(batch, "test")
        return y_pred, y_true

    def configure_optimizers(self) -> dict[str, Any]:
        train_cfg = self.cfg["train"]
        lr = float(train_cfg.get("lr", 1e-4))
        wd = float(train_cfg.get("weight_decay", 0.05))
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.1,
            anneal_strategy="cos",
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
