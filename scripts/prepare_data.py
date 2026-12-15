"""Preprocess THINGS-EEG2 raw recordings and extract DINOv2 / CLIP image embeddings."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from decaf.data.embeddings import (
    compute_clip_stats,
    extract_embeddings,
    load_embeddings,
    save_clip_stats,
)
from decaf.data.preprocessing import prepare_subject_data
from decaf.io import list_subject_archives, load_trial_archive, write_json

log = logging.getLogger(__name__)


def _collect_unique_images(out_root: Path, subject: int) -> tuple[list[str], list[Path], list[str]]:
    """Collect unique ``(stem, filepath)`` across train/val/test and train-only stems."""
    seen: dict[str, Path] = {}
    train_stems: set[str] = set()
    for split in ("train", "val", "test"):
        for path in list_subject_archives(out_root, subject, split):
            arch = load_trial_archive(path)
            for stem, fp in zip(arch.stem, arch.image_filepath, strict=True):
                s = str(stem)
                seen.setdefault(s, Path(str(fp)))
                if split == "train":
                    train_stems.add(s)
    stems = sorted(seen.keys())
    return stems, [seen[s] for s in stems], sorted(train_stems)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="Path to THINGS-EEG2 download dir")
    parser.add_argument("--out-root", type=Path, default=Path("data/things_eeg2"), help="Output root")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--sessions", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["dinov2", "clip_hidden", "clip_proj"],
        choices=["dinov2", "clip_hidden", "clip_proj"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-eeg", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    real_dir = args.out_root / "real"
    if not args.skip_eeg:
        for subject in args.subjects:
            prepare_subject_data(
                args.raw_root,
                real_dir,
                subject,
                sessions=tuple(args.sessions),
            )
        write_json(
            real_dir / "metadata.json",
            {"subjects": args.subjects, "sessions": args.sessions, "sfreq": 200.0, "epoch_start": -0.2, "epoch_duration": 1.0},
        )

    if not args.skip_embeddings:
        stems, filepaths, train_stems = _collect_unique_images(real_dir, args.subjects[0])
        emb_dir = args.out_root / "embeddings"
        for target in args.targets:
            extract_embeddings(
                stems,
                filepaths,
                emb_dir,
                target,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=args.device,
            )
        if "clip_proj" in args.targets:
            store = load_embeddings(emb_dir, "clip_proj")
            mean, std = compute_clip_stats(store, train_stems)
            save_clip_stats(emb_dir / "clip_proj" / "train_stats.npz", mean, std)
            log.info("Saved CLIP projection train stats to %s", emb_dir / "clip_proj" / "train_stats.npz")


if __name__ == "__main__":
    main()
