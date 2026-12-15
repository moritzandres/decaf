"""DeCaF Diffusion Transformer and conditional flow-matching Lightning module."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from decaf.channels import CH_NAMES, channel_positions_3d
from decaf.evaluation.fidelity import compute_ts_fid
from decaf.models.calibrator import DecoderFeatureLoss

HEAD_RADIUS: float = 0.1
POSITION_NOISE_STD: float = 0.0025
_UNBATCHED, _BATCHED = 2, 3
_NDIM_TOKENS = 3
_MIN_FREQS = 2
_COORD_DIM = 3


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, dim: int, expansion: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_up = nn.Linear(dim, expansion, bias=False)
        self.w_gate = nn.Linear(dim, expansion, bias=False)
        self.w_down = nn.Linear(expansion, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TimestepEmbedding(nn.Module):
    """Sinusoidal flow-time encoding followed by a two-layer MLP."""

    def __init__(self, dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000) -> Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(t, self.freq_dim))


class AdaLNModulation(nn.Module):
    """Projects a conditioning vector to ``n_mods`` adaLN modulation vectors."""

    def __init__(self, in_dim: int, out_dim: int, n_mods: int = 6) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_mods = n_mods
        self.silu = nn.SiLU()
        self.proj = nn.Linear(in_dim, n_mods * out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, c: Tensor) -> list[Tensor]:
        return list(self.proj(self.silu(c)).chunk(self.n_mods, dim=-1))


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class QKNormMultiheadAttention(nn.MultiheadAttention):
    """Self-attention with per-head LayerNorm on queries and keys."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.q_norm = nn.LayerNorm(embed_dim // num_heads)
        self.k_norm = nn.LayerNorm(embed_dim // num_heads)

    def forward(  # noqa: PLR0913, PLR0917
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = False,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, None]:
        if not (query is key is value):
            raise ValueError("QKNormMultiheadAttention supports self-attention only.")
        if key_padding_mask is not None or attn_mask is not None or is_causal or need_weights:
            raise ValueError("QKNormMultiheadAttention does not support masks or attention weights.")
        batch, n_tok, dim = query.shape
        head_dim = dim // self.num_heads
        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.view(batch, n_tok, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).reshape(batch, n_tok, dim)), None


class DiTBlock(nn.Module):
    """DiT block with adaLN-Zero self-attention and SwiGLU feed-forward."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 1.0,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = (
            QKNormMultiheadAttention(d_model, n_heads, dropout=dropout)
            if qk_norm
            else nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = SwiGLU(d_model, int(d_model * mlp_ratio), dropout=dropout)
        self.adaln = AdaLNModulation(d_model, d_model, n_mods=6)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = self.adaln(c)
        h = modulate(self.norm1(x), shift_sa, scale_sa)
        h = self.self_attn(h, h, h, need_weights=False)[0]
        x = x + gate_sa.unsqueeze(1) * h
        h = modulate(self.norm2(x), shift_ff, scale_ff)
        return x + gate_ff.unsqueeze(1) * self.ffn(h)


def _patchify(signal: Tensor, patch_size: int) -> Tensor:
    """``(B, C, T)`` -> ``(B, C * N, patch_size)`` in channel-major order."""
    batch, channels, samples = signal.shape
    padded = F.pad(signal, (0, (-samples) % patch_size))
    return padded.reshape(batch, channels, -1, patch_size).flatten(1, 2)


def _unpatchify(patches: Tensor, channels: int, samples: int) -> Tensor:
    return patches.reshape(patches.shape[0], channels, -1)[..., :samples]


def _integer_frequencies(n_freqs: int, period: float) -> Tensor:
    return 2 * math.pi * torch.arange(n_freqs, dtype=torch.float32) / period


class SpaceTimeFourierEncoding(nn.Module):
    """3D scalp coordinate + patch latency Fourier positional encoding."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        dim: int,
        n_space_freqs: int = 4,
        n_time_freqs: int = 16,
        space_extent: float = 1.2,
        head_radius: float = HEAD_RADIUS,
        time_min: float = -0.5,
        time_max: float = 1.5,
        noise_std: float = POSITION_NOISE_STD,
    ) -> None:
        super().__init__()
        if n_space_freqs < _MIN_FREQS or n_time_freqs < _MIN_FREQS:
            raise ValueError("n_space_freqs and n_time_freqs must be >= 2.")
        if space_extent <= 0 or head_radius <= 0 or time_max <= time_min:
            raise ValueError("Need space_extent, head_radius > 0 and time_min < time_max.")
        self.space_extent = space_extent
        self.head_radius = head_radius
        self.time_range = (float(time_min), float(time_max))
        self.noise_std = noise_std

        omega_space = _integer_frequencies(n_space_freqs, 2 * space_extent)
        grid = torch.cartesian_prod(omega_space, omega_space, omega_space)
        self.register_buffer("space_omega", grid, persistent=False)
        self.register_buffer(
            "time_omega",
            _integer_frequencies(n_time_freqs, time_max - time_min),
            persistent=False,
        )
        self.n_features = 2 * (grid.shape[0] + n_time_freqs)
        self.fourier_proj = nn.Linear(self.n_features, dim, bias=False)
        self.linear_branch = nn.Sequential(
            nn.Linear(4, dim, bias=False), nn.GELU(), nn.LayerNorm(dim)
        )
        self.ln = nn.LayerNorm(dim)

    def space_features(self, positions: Tensor) -> Tensor:
        phase = (positions / self.head_radius) @ self.space_omega.T.to(positions.dtype)
        return torch.cat([phase.cos(), phase.sin()], dim=-1)

    def time_features(self, times: Tensor) -> Tensor:
        phase = (times - self.time_range[0])[..., None] * self.time_omega.to(times.dtype)
        return torch.cat([phase.cos(), phase.sin()], dim=-1)

    def check_window(self, first: float, last: float) -> None:
        low, high = self.time_range
        if not (low <= first and last < high):
            raise ValueError(
                f"Patch latencies [{first:.3f}, {last:.3f}] s fall outside [{low}, {high}) s."
            )

    def forward(self, positions: Tensor, times: Tensor, validate: bool = True) -> Tensor:
        if validate:
            self.check_window(times.min().item(), times.max().item())
        positions = positions.float()
        times = times.float()
        if self.training and self.noise_std > 0:
            positions = positions + torch.randn_like(positions) * self.noise_std
        batch, channels, _ = positions.shape
        n_patches = times.shape[0]
        space = self.space_features(positions)[:, :, None].expand(-1, -1, n_patches, -1)
        time = self.time_features(times)[None, None].expand(batch, channels, -1, -1)
        coords = torch.cat(
            [
                (positions / self.head_radius)[:, :, None].expand(-1, -1, n_patches, -1),
                times[None, None, :, None].expand(batch, channels, -1, 1),
            ],
            dim=-1,
        )
        fourier = self.fourier_proj(torch.cat([space, time], dim=-1))
        return self.ln(fourier + self.linear_branch(coords)).flatten(1, 2)


class DeCaF(nn.Module):
    """adaLN-Zero DiT over spatio-temporal EEG patches with 3D electrode encoding."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        eeg_cfg = cfg["eeg"]
        dit_cfg = cfg["dit"]
        self.n_times = int(eeg_cfg["n_times"])
        self.sfreq = float(eeg_cfg["sfreq"])
        self.epoch_start = float(eeg_cfg.get("start", -0.2))
        self.d_model = int(dit_cfg["d_model"])
        self.patch_size = self._resolve_patch_size(self.n_times, dit_cfg)
        self.caption_channels = int(dit_cfg["caption_channels"])
        self.num_subjects = int(dit_cfg.get("num_subjects", 10))
        self.subject_dropout = float(dit_cfg.get("subject_dropout", 0.1))

        channels = dit_cfg.get("channels", None)
        channels = list(CH_NAMES if channels is None else channels)
        if int(eeg_cfg.get("n_channels", len(channels))) != len(channels):
            raise ValueError(
                f"eeg.n_channels={eeg_cfg['n_channels']} != len(channels)={len(channels)}."
            )
        self.register_buffer("channel_positions", torch.empty(0, 3), persistent=False)
        self.set_channels(channels)

        pe_cfg = dict(dit_cfg.get("pe", {}))
        self.position_encoding = SpaceTimeFourierEncoding(self.d_model, **pe_cfg)
        self.patch_proj = nn.Linear(self.patch_size, self.d_model)
        self.t_embed = TimestepEmbedding(self.d_model)
        self.cond_embed = nn.Sequential(
            nn.LayerNorm(self.caption_channels),
            nn.Linear(self.caption_channels, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.subject_embed = nn.Embedding(self.num_subjects + 1, self.d_model)
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    self.d_model,
                    int(dit_cfg["n_heads"]),
                    mlp_ratio=float(dit_cfg.get("mlp_ratio", 1.0)),
                    dropout=float(dit_cfg.get("dropout", 0.0)),
                    qk_norm=bool(dit_cfg.get("qk_norm", True)),
                )
                for _ in range(int(dit_cfg["n_layers"]))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.final_adaln = AdaLNModulation(self.d_model, self.d_model, n_mods=2)
        self.out_proj = nn.Linear(self.d_model, self.patch_size)
        self._init_weights()

    @staticmethod
    def _resolve_patch_size(n_times: int, dit_cfg: Mapping[str, Any]) -> int:
        n_patches = dit_cfg.get("n_patches", None)
        patch_size = dit_cfg.get("patch_size", None)
        if n_patches is not None:
            if not isinstance(n_patches, int) or n_patches < 1 or n_times % n_patches:
                raise ValueError(f"dit.n_patches={n_patches} must divide eeg.n_times={n_times}.")
            derived = n_times // n_patches
            if patch_size is not None and patch_size != derived:
                raise ValueError("dit.patch_size disagrees with dit.n_patches.")
            return derived
        return 40 if patch_size is None else int(patch_size)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaln.proj.weight)
            nn.init.zeros_(block.adaln.proj.bias)
        nn.init.zeros_(self.final_adaln.proj.weight)
        nn.init.zeros_(self.final_adaln.proj.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @property
    def n_channels(self) -> int:
        return self.channel_positions.shape[0]

    def set_channels(
        self, channels: Sequence[str] | None = None, positions: Tensor | None = None
    ) -> None:
        if positions is None:
            if channels is None:
                raise ValueError("Pass channel names or positions.")
            positions = channel_positions_3d(list(channels))
        if positions.ndim != _UNBATCHED or positions.shape[-1] != _COORD_DIM:
            raise ValueError("positions must be (C, 3) in meters.")
        self.channel_names = list(channels) if channels is not None else None
        self.channel_positions = positions.to(
            device=self.channel_positions.device, dtype=torch.float32
        )

    @contextmanager
    def channels(
        self, channels: Sequence[str] | None = None, positions: Tensor | None = None
    ) -> Iterator[None]:
        saved = (self.channel_names, self.channel_positions)
        self.set_channels(channels, positions)
        try:
            yield
        finally:
            self.channel_names, self.channel_positions = saved

    def pool_condition(self, cond: Tensor) -> Tensor:
        if cond.ndim == _NDIM_TOKENS:
            cond = cond.mean(dim=1)
        if cond.shape[-1] != self.caption_channels:
            raise ValueError(
                f"Condition width {cond.shape[-1]} != dit.caption_channels={self.caption_channels}."
            )
        return cond

    def _patch_times(self, samples: int, device: torch.device) -> Tensor:
        n_patches = -(-samples // self.patch_size)
        index = torch.arange(n_patches, device=device, dtype=torch.float32)
        return self.epoch_start + index * self.patch_size / self.sfreq

    def forward(  # noqa: PLR0913, PLR0917
        self,
        x: Tensor,
        t: Tensor,
        cond: Tensor,
        cond_mask: Tensor | None = None,
        subject_ids: Tensor | None = None,
        channel_positions: Tensor | None = None,
    ) -> Tensor:
        if cond_mask is not None:
            raise ValueError("DeCaF uses adaLN conditioning and expects cond_mask=None.")
        batch, channels, samples = x.shape
        positions = self.channel_positions if channel_positions is None else channel_positions
        shared_positions = positions.ndim == _UNBATCHED
        if shared_positions:
            positions = positions[None].expand(batch, -1, -1)
        if positions.shape != (batch, channels, 3):
            raise ValueError(
                f"channel_positions {tuple(positions.shape)} do not match x with {channels} channels."
            )
        positions = positions.to(x.device)

        n_patches = -(-samples // self.patch_size)
        self.position_encoding.check_window(
            self.epoch_start,
            self.epoch_start + (n_patches - 1) * self.patch_size / self.sfreq,
        )
        times = self._patch_times(samples, x.device)
        h = self.patch_proj(_patchify(x, self.patch_size))
        if not self.training and shared_positions:
            pe = self.position_encoding(positions[:1], times, validate=False)
            h = h + pe.to(h.dtype)
        else:
            h = h + self.position_encoding(positions, times, validate=False).to(h.dtype)

        if subject_ids is None:
            subj_idx = torch.full((batch,), self.num_subjects, dtype=torch.long, device=x.device)
        else:
            subj_idx = subject_ids.view(-1).long().clone()
            if self.training and self.subject_dropout > 0.0:
                drop_mask = torch.rand(batch, device=x.device) < self.subject_dropout
                subj_idx[drop_mask] = self.num_subjects

        c = (
            self.t_embed(t)
            + self.cond_embed(self.pool_condition(cond))
            + self.subject_embed(subj_idx)
        )
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_adaln(c)
        h = modulate(self.final_norm(h), shift, scale)
        return _unpatchify(self.out_proj(h), channels, samples)


class DeCaFModule(L.LightningModule):
    """Conditional flow matching with optional frozen-REVE decoder calibration.

    Internal time convention:
        ``t = 0`` is data, ``t = 1`` is noise, ``x_t = (1 - t) * x + t * eps``,
        velocity target ``u = eps - x``, one-step clean estimate
        ``x_hat = x_t - t * v_pred``. Sampling integrates ``t: 1 -> 0`` with
        Euler steps. (In paper notation, ``t_paper = 1 - t``.)
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg
        self.dit = DeCaF(cfg)

        flow_cfg = cfg["flow"]
        loss_cfg = flow_cfg["loss"]
        self.recon_type = str(loss_cfg.get("recon", "l1"))
        if self.recon_type not in ("l1", "mse"):
            raise ValueError(f"flow.loss.recon must be 'l1' or 'mse', got {self.recon_type!r}")
        self.weight_decoder = float(loss_cfg.get("weight_decoder", 0.01))
        self.cfg_dropout = float(flow_cfg.get("cfg_dropout", 0.1))
        self.n_inference_steps = int(flow_cfg.get("n_inference_steps", 25))
        self.guidance_scale = float(flow_cfg.get("guidance_scale", 3.5))

        self.uncond_tokens = nn.Parameter(torch.zeros(1, self.dit.caption_channels))
        self.val_min_samples = 256

        # Held unregistered so the frozen calibrator never enters state_dict or optimizer.
        object.__setattr__(self, "_decoder_loss", None)

    @property
    def decoder_loss(self) -> DecoderFeatureLoss | None:
        if self.weight_decoder <= 0.0:
            return None
        if self._decoder_loss is None:
            loss_cfg = self.cfg["flow"]["loss"]["decoder"]
            ch_names = list(loss_cfg.get("ch_names") or CH_NAMES)
            with torch.inference_mode(False):
                mod = DecoderFeatureLoss.from_cfg(
                    loss_cfg, ch_names, int(self.cfg["eeg"]["n_times"])
                )
            object.__setattr__(self, "_decoder_loss", mod)
        return self._decoder_loss

    def _compute_losses(
        self, eeg: Tensor, cond: Tensor, subject_ids: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        batch = eeg.shape[0]
        t = torch.rand(batch, device=eeg.device, dtype=eeg.dtype)
        noise = torch.randn_like(eeg)
        t_exp = t[:, None, None]
        x_t = (1.0 - t_exp) * eeg + t_exp * noise
        vel_target = noise - eeg

        cond = self.dit.pool_condition(cond)
        if self.training and self.cfg_dropout > 0.0:
            dropped = torch.rand(batch, device=eeg.device) < self.cfg_dropout
            cond_in = torch.where(dropped[:, None], self.uncond_tokens.expand(batch, -1), cond)
        else:
            dropped = torch.zeros(batch, dtype=torch.bool, device=eeg.device)
            cond_in = cond

        vel_pred = self.dit(x_t, t, cond_in, None, subject_ids=subject_ids)
        loss_recon = (
            F.l1_loss(vel_pred, vel_target)
            if self.recon_type == "l1"
            else F.mse_loss(vel_pred, vel_target)
        )
        total = loss_recon
        parts: dict[str, Tensor] = {
            "loss_recon": loss_recon.detach(),
            "l2_loss": F.mse_loss(vel_pred.detach(), vel_target),
        }

        if self.weight_decoder > 0.0 and self.decoder_loss is not None:
            x_hat = x_t - t_exp * vel_pred
            loss_dec, dec_parts = self.decoder_loss(eeg, x_hat, t_exp, keep=~dropped)
            total = total + self.weight_decoder * loss_dec
            parts["loss_decoder"] = loss_dec.detach()
            parts.update(dec_parts)

        return total, parts

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        loss, parts = self._compute_losses(
            batch["eeg"], batch["cond"], batch["subject_id"]
        )
        self.log("train/loss", loss, prog_bar=True)
        for name, value in parts.items():
            self.log(f"train/{name}", value)
        return loss

    @torch.inference_mode()
    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        eeg, cond, subject_ids = batch["eeg"], batch["cond"], batch["subject_id"]
        loss, parts = self._compute_losses(eeg, cond, subject_ids)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        for name, value in parts.items():
            self.log(f"val/{name}", value, sync_dist=True)

        if not hasattr(self, "_val_eeg"):
            self._val_eeg, self._val_cond, self._val_subj, self._val_count = [], [], [], 0
        if self._val_count < self.val_min_samples:
            need = self.val_min_samples - self._val_count
            self._val_eeg.append(eeg[:need].cpu())
            self._val_cond.append(cond[:need].cpu())
            self._val_subj.append(subject_ids[:need].cpu())
            self._val_count += len(eeg[:need])

    @torch.inference_mode()
    def on_validation_epoch_end(self) -> None:
        if not hasattr(self, "_val_eeg"):
            return
        if self._val_count >= self.val_min_samples and self.trainer.is_global_zero and not self.trainer.sanity_checking:
            real = torch.cat(self._val_eeg, dim=0).to(self.device)
            cond = torch.cat(self._val_cond, dim=0).to(self.device)
            subj = torch.cat(self._val_subj, dim=0).to(self.device)
            gen = self.sample(cond, subject_ids=subj)
            self.log("val/ts_fid", compute_ts_fid(real, gen), sync_dist=False, rank_zero_only=True)
        del self._val_eeg, self._val_cond, self._val_subj, self._val_count

    @torch.inference_mode()
    def sample(
        self,
        cond: Tensor,
        subject_ids: Tensor | None = None,
        n_steps: int | None = None,
        guidance_scale: float | None = None,
    ) -> Tensor:
        """Generate synthetic EEG ``(B, C, T)`` via Euler integration with CFG."""
        steps = n_steps or self.n_inference_steps
        gs = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        batch = cond.shape[0]
        cond = self.dit.pool_condition(cond)
        uncond = self.uncond_tokens.expand(batch, -1)

        x = torch.randn(
            batch, self.dit.n_channels, self.dit.n_times, device=self.device, dtype=cond.dtype
        )
        timesteps = torch.linspace(1.0, 0.0, steps + 1, device=self.device)

        cond_pair = torch.cat([cond, uncond], dim=0)
        subj_pair = None if subject_ids is None else torch.cat([subject_ids, subject_ids], dim=0)

        for i in range(steps):
            t_curr = timesteps[i]
            dt = timesteps[i + 1] - t_curr
            t_batch = t_curr.expand(2 * batch)
            vel = self.dit(torch.cat([x, x], dim=0), t_batch, cond_pair, None, subject_ids=subj_pair)
            v_cond, v_uncond = vel[:batch], vel[batch:]
            v = v_uncond + gs * (v_cond - v_uncond)
            x = x + v * dt
        return x

    def configure_optimizers(self) -> torch.optim.Optimizer:
        train_cfg = self.cfg["train"]
        betas = tuple(float(b) for b in train_cfg.get("betas", (0.9, 0.999)))
        return torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=float(train_cfg.get("lr", 1e-4)),
            betas=betas,
            weight_decay=float(train_cfg.get("weight_decay", 0.05)),
        )
