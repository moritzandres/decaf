"""Train per-subject LaBraM evaluation, augmentation, or reconstruction decoders."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lightning as L
import numpy as np
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Sampler

from decaf.config import AttrDict, load_config, save_yaml
from decaf.data.dataset import (
    EEGImageDataset,
    MixtureSampler,
    RealPassSampler,
    scaled_budget,
)
from decaf.data.embeddings import EmbeddingStore, load_embeddings
from decaf.data.splits import split_train_halves, split_trtr_sessions, split_tstr_trials
from decaf.models.decoders import DecoderModule

log = logging.getLogger(__name__)
_THINGS_TRAIN_CONCEPTS = 1654


def _build_standard_split(
    args: argparse.Namespace,
    real_dir: Path,
    stores: list[EmbeddingStore],
    t_mean: np.ndarray | None,
    t_std: np.ndarray | None,
) -> tuple[EEGImageDataset, EEGImageDataset, None]:
    subj = args.subject
    if args.mode == "trtr":
        tr_ses, val_ses = split_trtr_sessions()
        train_ds = EEGImageDataset.from_archives(
            [(real_dir, subj, "train", "real")], stores, sessions=tr_ses, target_mean=t_mean, target_std=t_std
        )
        val_ds = EEGImageDataset.from_archives(
            [(real_dir, subj, "train", "real")], stores, sessions=val_ses, target_mean=t_mean, target_std=t_std
        )
        return train_ds, val_ds, None

    if args.mode == "trtr_half2":
        probe = EEGImageDataset.from_archives([(real_dir, subj, "train", "real")], stores)
        n_cats = len(set(map(str, probe.categories)))
        if n_cats < _THINGS_TRAIN_CONCEPTS:
            log.warning(
                "Only %d training concepts found for sub-%02d (expected %d across all 4 sessions); "
                "trtr_half2 concept split will differ from the full-session 50/50 split.",
                n_cats,
                subj,
                _THINGS_TRAIN_CONCEPTS,
            )
        _, h2 = split_train_halves(probe.categories, seed=42)
        half_ds = EEGImageDataset.from_archives(
            [(real_dir, subj, "train", "real")], stores, allowed_categories=h2, target_mean=t_mean, target_std=t_std
        )
        tr_idx, val_idx = split_tstr_trials(len(half_ds), valid_ratio=0.1, seed=33)
        return half_ds.subset(tr_idx), half_ds.subset(val_idx), None

    if args.synth_dir is None:
        raise ValueError("--synth-dir is required for tstr mode.")
    syn_ds = EEGImageDataset.from_archives([(args.synth_dir, subj, "train", "synthetic")], stores)
    tr_idx, val_idx = split_tstr_trials(len(syn_ds), valid_ratio=0.2, seed=33)
    return syn_ds.subset(tr_idx), syn_ds.subset(val_idx), None


def _build_aug_datasets(
    args: argparse.Namespace,
    cfg: AttrDict,
    real_dir: Path,
    stores: list[EmbeddingStore],
) -> tuple[EEGImageDataset, EEGImageDataset, Sampler[int]]:
    if args.synth_dir is None:
        raise ValueError(f"--synth-dir is required for {args.mode}.")
    subj = args.subject
    tr_ses, val_ses = split_trtr_sessions()
    if args.mode == "aug_imagenet":
        real_sub = EEGImageDataset.from_archives([(real_dir, subj, "train", "real")], stores, sessions=tr_ses)
        syn_sub = EEGImageDataset.from_archives([(args.synth_dir, subj, "train", "synthetic")], stores)
        train_ds = EEGImageDataset(
            eegs=np.concatenate([real_sub.eegs, syn_sub.eegs], axis=0),
            stems=np.concatenate([real_sub.stems, syn_sub.stems], axis=0),
            categories=np.concatenate([real_sub.categories, syn_sub.categories], axis=0),
            filepaths=np.concatenate([real_sub.filepaths, syn_sub.filepaths], axis=0),
            subject_ids=np.concatenate([real_sub.subject_ids, syn_sub.subject_ids], axis=0),
            origins=np.concatenate([real_sub.origins, syn_sub.origins], axis=0),
            embeddings=stores,
        )
    else:
        train_ds = EEGImageDataset.from_archives(
            [(real_dir, subj, "train", "real"), (args.synth_dir, subj, "train", "synthetic")],
            stores,
            sessions=tr_ses,
        )
    val_ds = EEGImageDataset.from_archives([(real_dir, subj, "train", "real")], stores, sessions=val_ses)
    sampler = RealPassSampler(
        train_ds.origins,
        synthetic_share=float(args.synthetic_share),
        seed=int(cfg.train.seed),
    )
    return train_ds, val_ds, sampler


def _build_datasets(
    args: argparse.Namespace, cfg: AttrDict
) -> tuple[EEGImageDataset, EEGImageDataset, Sampler[int] | None]:
    real_dir = args.data_root / "real"
    target_name = str(cfg.target)
    stores = [load_embeddings(args.data_root / "embeddings", target_name)]

    t_mean = t_std = None
    if target_name == "clip_proj":
        stats_path = args.data_root / "embeddings" / "clip_proj" / "train_stats.npz"
        with np.load(stats_path) as f:
            t_mean, t_std = f["mean"], f["std"]

    if args.mode in ("trtr", "trtr_half2", "tstr"):
        return _build_standard_split(args, real_dir, stores, t_mean, t_std)

    if args.mode in ("aug_imagenet", "recon_imagenet") and args.imagenet_dir is not None:
        im_emb_dir = args.imagenet_dir / "embeddings"
        if (im_emb_dir / target_name / "features.npy").exists():
            stores.append(load_embeddings(im_emb_dir, target_name))
        else:
            log.warning("No %s embeddings found in %s; checking main store.", target_name, im_emb_dir)

    if args.mode in ("aug_things", "aug_imagenet"):
        return _build_aug_datasets(args, cfg, real_dir, stores)

    # Reconstruction modes (Appendix A.6: MixtureSampler at budget x1.5, share 1/3)
    subj = args.subject
    sources = [(real_dir, subj, "train", "real")]
    if args.mode in ("recon_things", "recon_imagenet"):
        if args.synth_dir is None:
            raise ValueError(f"--synth-dir is required for {args.mode}.")
        sources.append((args.synth_dir, subj, "train", "synthetic"))
    train_ds = EEGImageDataset.from_archives(sources, stores, target_mean=t_mean, target_std=t_std)
    val_ds = EEGImageDataset.from_archives(
        [(real_dir, subj, "val", "real")], stores, target_mean=t_mean, target_std=t_std
    )
    n_real = int((train_ds.origins == "real").sum())
    num_samples = scaled_budget(n_real, float(cfg.get("budget_multiplier", 1.5)))
    share = None if args.mode == "recon_real" else float(cfg.get("synthetic_share", args.synthetic_share))
    sampler = MixtureSampler(train_ds.origins, num_samples=num_samples, synthetic_share=share, seed=int(cfg.train.seed))
    return train_ds, val_ds, sampler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["trtr", "trtr_half2", "tstr", "aug_things", "aug_imagenet", "recon_real", "recon_things", "recon_imagenet"],
        required=True,
    )
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--target", choices=["clip", "dinov2", "recon_clip"], default="clip")
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--synth-dir", type=Path, default=None)
    parser.add_argument("--imagenet-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--synthetic-share", type=float, default=1.0 / 3.0)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg_map = {
        "clip": "configs/decoders/labram_clip.yaml",
        "dinov2": "configs/decoders/labram_dinov2.yaml",
        "recon_clip": "configs/decoders/labram_recon.yaml",
    }
    cfg = load_config(cfg_map[args.target], args.override)
    L.seed_everything(int(cfg.train.seed), workers=True)

    train_ds, val_ds, sampler = _build_datasets(args, cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
    )

    module = DecoderModule(cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, args.out_dir / "config.yaml")

    ckpt_cb = ModelCheckpoint(
        dirpath=args.out_dir,
        monitor=str(cfg.train.monitor),
        mode=str(cfg.train.mode),
        save_top_k=1,
        filename="best",
        save_last=True,
    )
    callbacks = [ckpt_cb]
    if int(cfg.train.patience) < int(cfg.train.max_epochs):
        callbacks.append(
            EarlyStopping(
                monitor=str(cfg.train.monitor),
                mode=str(cfg.train.mode),
                patience=int(cfg.train.patience),
            )
        )
    trainer = L.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=int(cfg.train.max_epochs),
        precision=str(cfg.train.precision),
        gradient_clip_val=float(cfg.train.gradient_clip_val),
        callbacks=callbacks,
        default_root_dir=args.out_dir,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    log.info("Best decoder checkpoint: %s", ckpt_cb.best_model_path)


if __name__ == "__main__":
    main()
