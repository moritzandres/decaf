"""Train baselines: BERG, Concept2Brain (stage 1 & 2), JET, or residual Gaussian noise."""

from __future__ import annotations

import argparse
import collections
import logging
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from decaf.config import (
    AttrDict,
    deep_merge,
    load_config,
    load_yaml,
    save_yaml,
    to_attr_dict,
)
from decaf.data.dataset import EEGImageDataset
from decaf.data.embeddings import EmbeddingStore, load_embeddings
from decaf.data.splits import split_generator_val_trials
from decaf.io import write_json
from decaf.models.baselines.berg import MultiRepeatLinearBaseline
from decaf.models.baselines.concept2brain import Concept2BrainModule
from decaf.models.baselines.jet import JetModule
from decaf.models.baselines.residual_noise import (
    fit_residual_covariance,
    save_noise_model,
)

log = logging.getLogger(__name__)


def _gather_subject_repeats(real_dir: Path, emb_store: EmbeddingStore, subject: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ds = EEGImageDataset.from_archives([(real_dir, subject, "train", "real")], emb_store)
    by_stem: dict[str, list[int]] = collections.defaultdict(list)
    for idx, stem in enumerate(ds.stems):
        by_stem[str(stem)].append(idx)
    stems = sorted(by_stem.keys())
    n_reps = min(len(by_stem[s]) for s in stems)
    eegs = np.stack([np.stack([ds.eegs[i] for i in by_stem[s][:n_reps]], axis=0) for s in stems], axis=0)
    feats = emb_store.lookup(stems)
    return feats, eegs, stems


def _train_berg(cfg: AttrDict, data_root: Path, out_dir: Path, subjects: list[int]) -> None:
    real_dir = data_root / "real"
    emb_store = load_embeddings(data_root / "embeddings", "dinov2")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.yaml")

    for subj in subjects:
        feats, eeg_reps, _ = _gather_subject_repeats(real_dir, emb_store, subj)
        n_rep_cfg = cfg.berg.get("n_repeats")
        if n_rep_cfg == 1:
            eeg_reps = eeg_reps.mean(axis=1, keepdims=True)
        elif n_rep_cfg is not None:
            eeg_reps = eeg_reps[:, : int(n_rep_cfg)]
        model = MultiRepeatLinearBaseline(
            n_components=int(cfg.berg.pca_components),
            feature_pooling=str(cfg.berg.feature_pooling),
        )
        model.fit(feats, eeg_reps)
        model.save(out_dir / f"subject-{subj:02d}.joblib")
        log.info("Saved BERG for sub-%02d", subj)


def _train_lightning_baseline(cfg: AttrDict, args: argparse.Namespace) -> None:
    model_name = str(args.model)
    L.seed_everything(int(cfg.train.seed), workers=True)
    real_dir = args.data_root / "real"
    emb_store = load_embeddings(args.data_root / "embeddings", "dinov2")
    full_ds = EEGImageDataset.from_archives([(real_dir, s, "train", "real") for s in args.subjects], emb_store)
    tr_idx, val_idx = split_generator_val_trials(full_ds.stems, valid_ratio=0.1, seed=33)

    train_loader = DataLoader(
        full_ds.subset(tr_idx),
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
    )
    val_loader = DataLoader(
        full_ds.subset(val_idx),
        batch_size=int(cfg.train.val_batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
    )

    if model_name == "c2b":
        module: L.LightningModule = Concept2BrainModule(cfg)
        if args.init_from is not None:
            state = torch.load(args.init_from, map_location="cpu", weights_only=False)["state_dict"]
            module.load_state_dict(state, strict=True)
    else:
        module = JetModule(cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, args.out_dir / "config.yaml")

    ckpt_cb = ModelCheckpoint(
        dirpath=args.out_dir,
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        filename="best",
        save_last=True,
    )
    early_cb = EarlyStopping(monitor="val/loss", mode="min", patience=int(cfg.train.patience))
    trainer_kwargs = {
        "accelerator": "auto",
        "devices": 1,
        "precision": str(cfg.train.precision),
        "gradient_clip_val": float(cfg.train.gradient_clip_val),
        "callbacks": [ckpt_cb, early_cb],
        "default_root_dir": args.out_dir,
    }
    if model_name == "c2b" and cfg.concept2brain.stage == "vae":
        trainer_kwargs["max_epochs"] = int(cfg.train.epochs)
    else:
        trainer_kwargs["max_steps"] = int(cfg.train.max_steps)
        trainer_kwargs["val_check_interval"] = int(cfg.train.val_check_interval)
        trainer_kwargs["check_val_every_n_epoch"] = None
        trainer_kwargs["accumulate_grad_batches"] = int(cfg.train.get("accumulate_grad_batches", 1))

    trainer = L.Trainer(**trainer_kwargs)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)


def _fit_residual_noise(args: argparse.Namespace) -> None:
    parent_type = str(args.parent_model)
    parent_ckpt = args.parent_ckpt
    real_dir = args.data_root / "real"
    emb_store = load_embeddings(args.data_root / "embeddings", "dinov2")
    if parent_type == "c2b":
        cfg = load_config(parent_ckpt.parent / "config.yaml")
        c2b = Concept2BrainModule.load_from_checkpoint(parent_ckpt, cfg=cfg, map_location=args.device).eval()

    for subj in args.subjects:
        feats, eeg_reps, _ = _gather_subject_repeats(real_dir, emb_store, subj)
        if parent_type == "berg":
            berg = MultiRepeatLinearBaseline.load(parent_ckpt / f"subject-{subj:02d}.joblib")
            pred = berg.predict_mean(feats)
        elif parent_type == "c2b":
            preds = []
            with torch.inference_mode():
                for lo in range(0, len(feats), 512):
                    cond = torch.from_numpy(feats[lo : lo + 512]).to(args.device)
                    s_ids = torch.full((len(cond),), subj - 1, dtype=torch.long, device=args.device)
                    preds.append(c2b.sample(cond, s_ids).cpu().numpy())
            pred = np.concatenate(preds, axis=0)
        else:
            raise ValueError(f"Residual noise only applies to deterministic baselines (berg/c2b), got {parent_type!r}")

        residuals = (eeg_reps - pred[:, None]).reshape(-1, *pred.shape[1:])
        mean, factor, stats = fit_residual_covariance(residuals, zero_mean=True)
        save_noise_model(args.out_dir, subj, mean, factor)
        write_json(args.out_dir / f"sub-{subj:02d}_stats.json", stats)
        log.info("Fitted %s+N covariance for sub-%02d (trace=%.2f)", parent_type.upper(), subj, stats["trace"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["berg", "c2b", "jet", "residual_noise"], required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--init-from", type=Path, default=None, help="Stage-1 checkpoint for C2B stage 2")
    parser.add_argument("--parent-model", choices=["berg", "c2b"], default="berg")
    parser.add_argument("--parent-ckpt", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    if args.model == "residual_noise":
        if args.parent_ckpt is None:
            parser.error("--parent-ckpt is required for residual_noise")
        _fit_residual_noise(args)
        return

    default_cfg = Path("configs/baselines") / f"{args.model}.yaml"
    cfg_path = args.config or default_cfg
    data_cfg = load_yaml(args.data_config)
    model_cfg = load_config(cfg_path, args.override)
    cfg = to_attr_dict(deep_merge(data_cfg, model_cfg))

    if args.model == "berg":
        _train_berg(cfg, args.data_root, args.out_dir, args.subjects)
    else:
        _train_lightning_baseline(cfg, args)


if __name__ == "__main__":
    main()
