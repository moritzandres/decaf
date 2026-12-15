"""Concept2Brain baseline: conditional conv-VAE + latent regressor."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor, nn

CANONICAL_SUBJECTS = 10
KERNEL_SIZE = 3
STRIDE = 2
PADDING = 1
CONV_CHANNELS = (32, 64, 128)
STAGES = ("vae", "latent")


def _conv_out(size: int) -> int:
    return (size + 2 * PADDING - KERNEL_SIZE) // STRIDE + 1


class ConditionalVAE(nn.Module):
    """Subject-conditioned 2D convolutional VAE over EEG."""

    def __init__(self, n_channels: int, n_times: int, latent_dim: int, n_subjects: int = CANONICAL_SUBJECTS) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.latent_dim = latent_dim
        self.n_subjects = n_subjects

        c1, c2, c3 = CONV_CHANNELS
        conv_kwargs = {"kernel_size": KERNEL_SIZE, "stride": STRIDE, "padding": PADDING}
        self.conv1 = nn.Conv2d(1, c1, **conv_kwargs)
        self.conv2 = nn.Conv2d(c1, c2, **conv_kwargs)
        self.conv3 = nn.Conv2d(c2, c3, **conv_kwargs)

        self._enc_h = _conv_out(_conv_out(_conv_out(n_channels)))
        self._enc_w = _conv_out(_conv_out(_conv_out(n_times)))
        self._flat = c3 * self._enc_h * self._enc_w

        self.fc_mu = nn.Linear(self._flat + self.n_subjects, latent_dim)
        self.fc_logvar = nn.Linear(self._flat + self.n_subjects, latent_dim)
        self.fc_decode = nn.Linear(latent_dim + self.n_subjects, self._flat)
        deconv_kwargs = {**conv_kwargs, "output_padding": 1}
        self.deconv1 = nn.ConvTranspose2d(c3, c2, **deconv_kwargs)
        self.deconv2 = nn.ConvTranspose2d(c2, c1, **deconv_kwargs)
        self.deconv3 = nn.ConvTranspose2d(c1, 1, **deconv_kwargs)

    def encode(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = torch.relu(self.conv3(h))
        h = torch.cat([h.flatten(start_dim=1), c], dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: Tensor, c: Tensor) -> Tensor:
        h = torch.relu(self.fc_decode(torch.cat([z, c], dim=1)))
        h = h.view(-1, CONV_CHANNELS[2], self._enc_h, self._enc_w)
        h = torch.relu(self.deconv1(h))
        h = torch.relu(self.deconv2(h))
        h = self.deconv3(h)
        return h[:, :, : self.n_channels, : self.n_times]

    def forward(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(x, c)
        return self.decode(self.reparameterize(mu, logvar), c), mu, logvar


class LatentNN(nn.Module):
    """MLP mapping image embedding + subject one-hot to VAE latent space."""

    def __init__(
        self,
        caption_channels: int,
        latent_dim: int,
        hidden_dims: tuple[int, int] = (256, 512),
        n_subjects: int = CANONICAL_SUBJECTS,
    ) -> None:
        super().__init__()
        self.caption_channels = caption_channels
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(caption_channels + n_subjects, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, latent_dim)
        self.elu = nn.ELU()

    def forward(self, cond: Tensor, c: Tensor) -> Tensor:
        h = self.elu(self.fc1(torch.cat([cond, c], dim=1)))
        h = self.elu(self.fc2(h))
        return self.fc3(h)


class Concept2BrainModule(L.LightningModule):
    """Two-stage Concept2Brain trainer and deterministic sampler."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg
        c2b = cfg["concept2brain"]
        self.stage = str(c2b["stage"])
        if self.stage not in STAGES:
            raise ValueError(f"concept2brain.stage={self.stage!r} must be in {STAGES}.")

        self.n_channels = int(cfg["eeg"]["n_channels"])
        self.n_times = int(cfg["eeg"]["n_times"])
        self.caption_channels = int(c2b["caption_channels"])

        self.vae = ConditionalVAE(self.n_channels, self.n_times, int(c2b["latent_dim"]))
        self.latent_nn = LatentNN(
            self.caption_channels,
            int(c2b["latent_dim"]),
            tuple(int(d) for d in c2b["latent_hidden_dims"]),
        )
        if self.stage == "latent":
            for param in self.vae.parameters():
                param.requires_grad_(False)

    def _subject_one_hot(self, subject_ids: Tensor) -> Tensor:
        return F.one_hot(subject_ids.reshape(-1).long(), num_classes=CANONICAL_SUBJECTS).float()

    def _pool_condition(self, cond: Tensor) -> Tensor:
        ndim_tokens = 3
        if cond.ndim == ndim_tokens:
            cond = cond.mean(dim=1)
        if cond.shape[-1] != self.caption_channels:
            raise ValueError(f"Condition dim {cond.shape[-1]} != {self.caption_channels}.")
        return cond

    def beta(self) -> float:
        c2b = self.cfg["concept2brain"]
        ramp = 1.0 + math.exp(-float(c2b["beta_steepness"]) * (self.current_epoch - float(c2b["beta_midpoint"])))
        return float(c2b["beta_factor"]) / ramp

    def _step(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, Tensor]]:
        eeg = batch["eeg"].unsqueeze(1)
        c = self._subject_one_hot(batch["subject_id"])
        if self.stage == "vae":
            x_recon, mu, logvar = self.vae(eeg, c)
            recon = F.mse_loss(x_recon, eeg, reduction="sum") / eeg.shape[0]
            kl = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean()
            return recon + self.beta() * kl, {"kl": kl.detach(), "beta": torch.tensor(self.beta())}

        z = self.latent_nn(self._pool_condition(batch["cond"]), c)
        return F.mse_loss(self.vae.decode(z, c), eeg), {}

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        loss, extras = self._step(batch)
        self.log("train/loss", loss, prog_bar=True)
        for name, val in extras.items():
            self.log(f"train/{name}", val)
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        loss, _ = self._step(batch)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        params = [p for p in self.parameters() if p.requires_grad]
        lr = float(self.cfg["concept2brain"]["lr"][self.stage])
        return torch.optim.Adam(params, lr=lr)

    @torch.inference_mode()
    def sample(self, cond: Tensor, subject_ids: Tensor) -> Tensor:
        c = self._subject_one_hot(subject_ids)
        z = self.latent_nn(self._pool_condition(cond), c)
        return self.vae.decode(z, c).squeeze(1)
