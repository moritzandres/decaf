"""Prepare concept-disjoint ImageNet subset and DINOv2 / CLIP image embeddings."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from decaf.data.embeddings import extract_embeddings
from decaf.data.imagenet import DEFAULT_WNIDS, sample_imagenet_subset
from decaf.io import write_json

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-root", type=Path, required=True, help="ImageNet-21K directory (<root>/<wnid>/)")
    parser.add_argument("--things-metadata", type=Path, default=None, help="Optional THINGS-EEG2 image_metadata.npy")
    parser.add_argument("--things-concepts", type=Path, default=None, help="Optional THINGS concepts TSV for from-scratch WordNet audit")
    parser.add_argument("--wnids", type=Path, default=DEFAULT_WNIDS, help="Audited WNID list (used when --things-concepts is omitted)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/imagenet_disjoint"))
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["dinov2", "clip_hidden", "clip_proj"],
        choices=["dinov2", "clip_hidden", "clip_proj"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stems, paths, wnids = sample_imagenet_subset(
        args.imagenet_root,
        args.things_metadata,
        things_concepts_tsv=args.things_concepts,
        wnids_path=None if args.things_concepts is not None else args.wnids,
        per_category=args.per_category,
        seed=args.seed,
    )
    log.info("Selected %d images across %d disjoint object categories.", len(stems), len(set(wnids)))
    if args.dry_run:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out_dir / "manifest.json",
        {
            "n_images": len(stems),
            "n_categories": len(set(wnids)),
            "per_category": args.per_category,
            "seed": args.seed,
            "stems": stems,
            "wnids": wnids,
            "filepaths": [str(p) for p in paths],
        },
    )
    for target in args.targets:
        extract_embeddings(
            stems,
            paths,
            args.out_dir / "embeddings",
            target,
            batch_size=args.batch_size,
            device=args.device,
        )


if __name__ == "__main__":
    main()
