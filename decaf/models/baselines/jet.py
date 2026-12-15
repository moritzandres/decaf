"""JET baseline: conditional flow matching over EEG with DeCaF conditioning and Euler-25."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from decaf.evaluation.fidelity import compute_ts_fid
from decaf.models.decaf import TimestepEmbedding, modulate

CANONICAL_SUBJECTS = 10
N_BLOCK_MODS = 6


def _pearson(x: Tensor, y: Tensor) -> Tensor:
    x_flat = x.reshape(x.shape[0], -1)
    y_flat = y.reshape(y.shape[0], -1)
    x_c = x_flat - x_flat.mean(dim=1, keepdim=True)
    y_c = y_flat - y_flat.mean(dim=1, keepdim=True)
    num = (x_c * y_c).sum(dim=1)
    denom = ((x_c.pow(2).sum(dim=1) + 1e-8) * (y_c.pow(2).sum(dim=1) + 1e-8)).sqrt()
    return (num / denom).clamp(-1.0, 1.0)


def consistency_loss(x: Tensor, x_hat: Tensor) -> Tensor:
    return F.l1_loss(x_hat.std(dim=-1), x.std(dim=-1)) + F.l1_loss(
        x_hat.mean(dim=-1), x.mean(dim=-1)
    )


def total_variation_loss(x_hat: Tensor) -> Tensor:
    return (x_hat[..., 1:] - x_hat[..., :-1]).abs().mean()


def correlation_loss(x: Tensor, x_hat: Tensor) -> Tensor:
    return 1.0 - _pearson(x, x_hat).mean()


def sincos_position_embedding(n_positions: int, dim: int) -> Tensor:
    if dim % 2:
        raise ValueError(f"sin-cos position embedding needs even dim, got {dim}.")
    omega = 1.0 / 10000 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0))
    angles = torch.arange(n_positions, dtype=torch.float64)[:, None] * omega[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1).float()[None]


class JetBlock(nn.Module):
    """JET transformer block with adaLN self-attention and GELU MLP."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * mlp_ratio), d_model),
            nn.Dropout(dropout),
        )
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, N_BLOCK_MODS * d_model))

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = self.adaln(c).chunk(
            N_BLOCK_MODS, dim=-1
        )
        h = modulate(self.norm1(x), shift_sa, scale_sa)
        h = self.attn(h, h, h, need_weights=False)[0]
        x = x + gate_sa.unsqueeze(1) * h
        h = modulate(self.norm2(x), shift_ff, scale_ff)
        return x + gate_ff.unsqueeze(1) * self.mlp(h)


class JetBackbone(nn.Module):
    """JET ViT backbone predicting clean EEG ``x_hat`` from noisy interpolant ``z``."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        eeg_cfg = cfg["eeg"]
        jet = cfg["jet"]
        self.n_channels = int(eeg_cfg["n_channels"])
        self.n_times = int(eeg_cfg["n_times"])
        self.patch_size = int(jet["patch_size"])
        self.d_model = int(jet["d_model"])
        self.caption_channels = int(jet["caption_channels"])
        self.subject_dropout = float(jet["subject_dropout"])

        if self.n_times % self.patch_size != 0:
            raise ValueError(f"eeg.n_times={self.n_times} not divisible by jet.patch_size={self.patch_size}")
        self.n_patches = self.n_times // self.patch_size

        self.patch_proj = nn.Linear(self.patch_size, self.d_model)
        self.register_buffer(
            "time_pos",
            sincos_position_embedding(self.n_patches, self.d_model)[:, None],
            persistent=False,
        )
        self.channel_emb = nn.Parameter(
            torch.randn(1, self.n_channels, 1, self.d_model) * 0.02
        )
        self.t_embed = TimestepEmbedding(self.d_model)
        self.cond_embed = nn.Sequential(
            nn.LayerNorm(self.caption_channels),
            nn.Linear(self.caption_channels, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.null_cond = nn.Parameter(torch.randn(self.d_model) * 0.02)
        self.subject_embed = nn.Embedding(CANONICAL_SUBJECTS + 1, self.d_model)
        self.blocks = nn.ModuleList(
            [
                JetBlock(
                    self.d_model,
                    int(jet["n_heads"]),
                    float(jet["mlp_ratio"]),
                    float(jet["dropout"]),
                )
                for _ in range(int(jet["n_layers"]))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(self.d_model, 2 * self.d_model))
        self.out_proj = nn.Linear(self.d_model, self.patch_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def pool_condition(self, cond: Tensor) -> Tensor:
        ndim_tokens = 3
        if cond.ndim == ndim_tokens:
            cond = cond.mean(dim=1)
        if cond.shape[-1] != self.caption_channels:
            raise ValueError(f"Condition dim {cond.shape[-1]} != {self.caption_channels}")
        return cond

    def conditioning_vector(
        self, t: Tensor, cond: Tensor, subject_ids: Tensor | None, drop_cond: Tensor
    ) -> Tensor:
        batch_size = t.shape[0]
        cond_vec = self.cond_embed(self.pool_condition(cond))
        cond_vec = torch.where(drop_cond[:, None], self.null_cond[None], cond_vec)
        if subject_ids is None:
            subj_idx = torch.full((batch_size,), CANONICAL_SUBJECTS, dtype=torch.long, device=t.device)
        else:
            subj_idx = subject_ids.reshape(-1).long().clone()
            if self.training and self.subject_dropout > 0.0:
                drop = torch.rand(batch_size, device=t.device) < self.subject_dropout
                subj_idx[drop] = CANONICAL_SUBJECTS
        return self.t_embed(t) + cond_vec + self.subject_embed(subj_idx)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        cond: Tensor,
        subject_ids: Tensor | None = None,
        drop_cond: Tensor | None = None,
    ) -> Tensor:
        batch_size = x.shape[0]
        if drop_cond is None:
            drop_cond = torch.zeros(batch_size, dtype=torch.bool, device=x.device)
        c = self.conditioning_vector(t, cond, subject_ids, drop_cond)
        patches = x.reshape(batch_size, self.n_channels, self.n_patches, self.patch_size)
        h = self.patch_proj(patches) + self.time_pos + self.channel_emb
        h = h.flatten(1, 2)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_adaln(c).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), shift, scale)
        return self.out_proj(h).reshape(batch_size, self.n_channels, self.n_times)


class JetModule(L.LightningModule):
    """Trains :class:`JetBackbone` under JET's flow, loss, EMA, and Euler-25 sampler."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg
        self.backbone = JetBackbone(cfg)
        self.ema = AveragedModel(
            self.backbone, multi_avg_fn=get_ema_multi_avg_fn(float(cfg["jet"]["ema_decay"]))
        )
        self.ema.requires_grad_(False)
        self.val_min_samples = 256

    def sample_t(self, batch_size: int, generator: torch.Generator | None = None) -> Tensor:
        jet = self.cfg["jet"]
        z = (
            torch.randn(batch_size, device=self.device, generator=generator)
            * float(jet["p_std"])
            + float(jet["p_mean"])
        )
        return torch.sigmoid(z)

    def forward(
        self,
        eeg: Tensor,
        cond: Tensor,
        subject_ids: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        batch_size = eeg.shape[0]
        t = self.sample_t(batch_size, generator)
        noise = torch.empty_like(eeg).normal_(generator=generator)
        t_exp = t[:, None, None]
        z = t_exp * eeg + (1.0 - t_exp) * noise
        drop_cond = (
            torch.rand(batch_size, device=eeg.device, generator=generator)
            < float(self.cfg["jet"]["cfg_dropout"])
            if self.training
            else torch.zeros(batch_size, dtype=torch.bool, device=eeg.device)
        )
        x_hat = self.backbone(z, t, cond, subject_ids, drop_cond)
        return eeg, x_hat

    def _loss(self, x: Tensor, x_hat: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        jet = self.cfg["jet"]
        loss_l1 = (x - x_hat).abs().mean()
        loss_cons = consistency_loss(x, x_hat)
        loss_tv = total_variation_loss(x_hat)
        loss_corr = correlation_loss(x, x_hat)
        total = (
            loss_l1
            + float(jet["loss_weight_cons"]) * loss_cons
            + float(jet["loss_weight_tv"]) * loss_tv
            + float(jet["loss_weight_corr"]) * loss_corr
        )
        return total, {
            "loss_l1": loss_l1.detach(),
            "loss_cons": loss_cons.detach(),
            "loss_tv": loss_tv.detach(),
            "loss_corr": loss_corr.detach(),
        }

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        loss, parts = self._loss(*self(batch["eeg"], batch["cond"], batch["subject_id"]))
        self.log("train/loss", loss, prog_bar=True)
        for name, value in parts.items():
            self.log(f"train/{name}", value)
        return loss

    def on_before_zero_grad(self, optimizer: torch.optim.Optimizer) -> None:
        self.ema.update_parameters(self.backbone)

    @torch.inference_mode()
    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        eeg, cond, subj = batch["eeg"], batch["cond"], batch["subject_id"]
        gen = torch.Generator(device=self.device).manual_seed(batch_idx)
        loss, parts = self._loss(*self(eeg, cond, subj, generator=gen))
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        for name, value in parts.items():
            self.log(f"val/{name}", value, sync_dist=True)
        if not hasattr(self, "_val_eeg"):
            self._val_eeg, self._val_cond, self._val_subj, self._val_count = [], [], [], 0
        if self._val_count < self.val_min_samples:
            need = self.val_min_samples - self._val_count
            self._val_eeg.append(eeg[:need].cpu())
            self._val_cond.append(cond[:need].cpu())
            self._val_subj.append(subj[:need].cpu())
            self._val_count += len(eeg[:need])

    @torch.inference_mode()
    def on_validation_epoch_end(self) -> None:
        if not hasattr(self, "_val_eeg"):
            return
        if self._val_count >= self.val_min_samples and self.trainer.is_global_zero and not self.trainer.sanity_checking:
            real = torch.cat(self._val_eeg, dim=0).to(self.device)
            cond = torch.cat(self._val_cond, dim=0).to(self.device)
            subj = torch.cat(self._val_subj, dim=0).to(self.device)
            gen = self.sample(cond=cond, subject_ids=subj)
            self.log("val/ts_fid", compute_ts_fid(real, gen), sync_dist=False, rank_zero_only=True)
        del self._val_eeg, self._val_cond, self._val_subj, self._val_count

    def configure_optimizers(self) -> dict[str, Any]:
        train_cfg = self.cfg["train"]
        jet = self.cfg["jet"]
        eff_batch = int(train_cfg["batch_size"]) * int(train_cfg.get("accumulate_grad_batches", 1))
        lr = float(jet["blr"]) * eff_batch / 256.0
        optimizer = torch.optim.AdamW(
            self.backbone.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=float(jet["weight_decay"]),
        )
        warmup = max(1, int(jet["warmup_steps"]))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def _guided_prediction(
        self,
        z: Tensor,
        t_value: float,
        cond: Tensor,
        subject_ids: Tensor | None,
        guidance_scale: float,
    ) -> Tensor:
        net = self.ema.module
        t = torch.full((z.shape[0],), t_value, device=z.device, dtype=z.dtype)
        drop_none = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
        x_cond = net(z, t, cond, subject_ids, drop_none)
        if guidance_scale == 1.0:
            return x_cond
        x_uncond = net(z, t, cond, subject_ids, ~drop_none)
        return x_uncond + guidance_scale * (x_cond - x_uncond)

    @torch.inference_mode()
    def sample(
        self,
        cond: Tensor,
        subject_ids: Tensor | None = None,
        n_steps: int | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        jet = self.cfg["jet"]
        steps = n_steps or int(jet.get("n_inference_steps", 25))
        gs = float(guidance_scale if guidance_scale is not None else jet["guidance_scale"])
        t_eps = float(jet["t_eps"])
        batch_size = cond.shape[0]
        z = torch.randn(
            batch_size, self.backbone.n_channels, self.backbone.n_times,
            device=self.device, dtype=cond.dtype,
        )
        schedule = torch.linspace(0.0, 1.0, steps + 1, device=self.device)
        for i in range(steps):
            t_cur = float(schedule[i])
            dt = float(schedule[i + 1]) - t_cur
            x1 = self._guided_prediction(z, t_cur, cond, subject_ids, gs)
            v1 = (x1 - z) / max(t_eps, 1.0 - t_cur)
            z = z + dt * v1
        return z
