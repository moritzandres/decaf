"""Run Appendix A.6 EEG-to-image reconstruction and compute all 8 metrics."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from decaf.config import load_config
from decaf.data.dataset import EEGImageDataset
from decaf.data.embeddings import load_embeddings
from decaf.evaluation.reconstruction import (
    evaluate_reconstructions,
    predict_and_standardize,
    reconstruct_images,
)
from decaf.io import write_json
from decaf.models.decoders import DecoderModule

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--decoder-ckpt", type=str, required=True, help="MSE decoder checkpoint path or pattern with {subject:02d}")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reconstruction"))
    parser.add_argument("--arm-name", default="decaf_things")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--upper-bound", action="store_true", help="Also reconstruct from true CLIP embeddings")
    parser.add_argument("--swav-weights", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    real_dir = args.data_root / "real"
    emb_store = load_embeddings(args.data_root / "embeddings", "clip_proj")
    stats_path = args.data_root / "embeddings" / "clip_proj" / "train_stats.npz"
    with np.load(stats_path) as f:
        t_mean, t_std = f["mean"], f["std"]

    per_subject_rows = []
    for subj in args.subjects:
        ckpt = Path(args.decoder_ckpt.format(subject=subj))
        if ckpt.is_dir():
            ckpt = ckpt / "best.ckpt"
        cfg = load_config(ckpt.parent / "config.yaml")
        model = DecoderModule.load_from_checkpoint(ckpt, cfg=cfg, map_location=args.device, strict=True).to(args.device).eval()

        train_ds = EEGImageDataset.from_archives(
            [(real_dir, subj, "train", "real")], emb_store, target_mean=t_mean, target_std=t_std
        )
        eval_ds = EEGImageDataset.from_archives(
            [(real_dir, subj, "test", "real")], emb_store, target_mean=t_mean, target_std=t_std
        )
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=2)
        eval_loader = DataLoader(eval_ds, batch_size=256, shuffle=False, num_workers=2)

        pred_npz = args.out_dir / "predictions" / args.arm_name / f"sub-{subj:02d}.npz"
        predict_and_standardize(model, train_loader, eval_loader, stats_path, pred_npz, device=args.device)

        img_dir = args.out_dir / "images" / args.arm_name / f"sub-{subj:02d}"
        reconstruct_images(pred_npz, img_dir, use_gt=False, device=args.device)

        filepaths = np.load(pred_npz)["filepaths"].tolist()
        metrics = evaluate_reconstructions(img_dir, filepaths, swav_weights=args.swav_weights, device=args.device)
        per_subject_rows.append({"arm": args.arm_name, "subject": subj, **metrics})
        log.info("sub-%02d recon metrics: %s", subj, metrics)

        if args.upper_bound and subj == args.subjects[0]:
            gt_dir = args.out_dir / "images" / "gt_embedding"
            reconstruct_images(pred_npz, gt_dir, use_gt=True, device=args.device)
            gt_metrics = evaluate_reconstructions(gt_dir, filepaths, swav_weights=args.swav_weights, device=args.device)
            write_json(args.out_dir / "upper_bound_metrics.json", gt_metrics)

    df = pd.DataFrame(per_subject_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / f"{args.arm_name}_metrics.csv", index=False)


if __name__ == "__main__":
    main()
