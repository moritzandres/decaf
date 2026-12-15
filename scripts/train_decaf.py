"""Train DeCaF (S/M/L/XL/XXL or objective ablations) on THINGS-EEG2."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader

from decaf.config import deep_merge, load_config, load_yaml, save_yaml, to_attr_dict
from decaf.data.dataset import EEGImageDataset
from decaf.data.embeddings import load_embeddings
from decaf.data.splits import split_generator_val_trials
from decaf.models.decaf import DeCaFModule

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/decaf/xl.yaml"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--calibrator-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/decaf_xl"))
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)
    model_cfg = load_config(args.config, args.override)
    cfg = to_attr_dict(deep_merge(data_cfg, model_cfg))
    if args.calibrator_ckpt is not None:
        cfg.flow.loss.decoder.checkpoint = str(args.calibrator_ckpt)

    L.seed_everything(int(cfg.train.seed), workers=True)

    real_dir = args.data_root / "real"
    emb_store = load_embeddings(args.data_root / "embeddings", "dinov2")
    sources = [(real_dir, s, "train", "real") for s in args.subjects]
    full_ds = EEGImageDataset.from_archives(sources, emb_store)
    tr_idx, val_idx = split_generator_val_trials(full_ds.stems, valid_ratio=0.1, seed=33)
    train_ds = full_ds.subset(tr_idx)
    val_ds = full_ds.subset(val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.train.val_batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=True,
    )

    module = DeCaFModule(cfg)
    if bool(cfg.train.get("compile", False)) and torch.cuda.is_available():
        module.dit = torch.compile(module.dit)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, args.out_dir / "config.yaml")

    callbacks = [
        ModelCheckpoint(
            dirpath=args.out_dir,
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            filename="best",
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    every = cfg.train.get("every_n_train_steps")
    if every:
        callbacks.append(
            ModelCheckpoint(
                dirpath=args.out_dir / "steps",
                every_n_train_steps=int(every),
                save_top_k=-1,
                filename="step{step:06d}",
                auto_insert_metric_name=False,
            )
        )

    trainer = L.Trainer(
        accelerator="auto",
        devices=1,
        max_steps=int(cfg.train.max_steps),
        precision=str(cfg.train.precision),
        gradient_clip_val=float(cfg.train.gradient_clip_val),
        val_check_interval=int(cfg.train.val_check_interval),
        check_val_every_n_epoch=None,
        callbacks=callbacks,
        default_root_dir=args.out_dir,
    )
    trainer.fit(
        module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=str(args.resume) if args.resume else None,
    )


if __name__ == "__main__":
    main()
