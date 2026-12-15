"""Train the pooled 10-subject REVE-DINOv2 calibrator decoder."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from decaf.config import load_config, save_yaml
from decaf.data.dataset import EEGImageDataset
from decaf.data.embeddings import load_embeddings
from decaf.data.splits import split_train_halves
from decaf.models.decoders import DecoderModule

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/decoders/reve_calibrator.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/reve_calibrator"))
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--train-half", choices=["all", "half1", "half2"], default="all")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    L.seed_everything(int(cfg.train.seed), workers=True)

    real_dir = args.data_root / "real"
    emb_store = load_embeddings(args.data_root / "embeddings", str(cfg.target))

    train_sources = [(real_dir, s, "train", "real") for s in args.subjects]
    val_sources = [(real_dir, s, "val", "real") for s in args.subjects]

    allowed = None
    if args.train_half != "all":
        probe_ds = EEGImageDataset.from_archives(train_sources[:1], emb_store)
        h1, h2 = split_train_halves(probe_ds.categories, seed=42)
        allowed = h1 if args.train_half == "half1" else h2

    train_ds = EEGImageDataset.from_archives(train_sources, emb_store, allowed_categories=allowed)
    val_ds = EEGImageDataset.from_archives(val_sources, emb_store)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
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
    early_cb = EarlyStopping(
        monitor=str(cfg.train.monitor),
        mode=str(cfg.train.mode),
        patience=int(cfg.train.patience),
    )
    trainer = L.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=int(cfg.train.max_epochs),
        precision=str(cfg.train.precision),
        gradient_clip_val=float(cfg.train.gradient_clip_val),
        callbacks=[ckpt_cb, early_cb],
        default_root_dir=args.out_dir,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    log.info("Best calibrator checkpoint: %s", ckpt_cb.best_model_path)


if __name__ == "__main__":
    main()
