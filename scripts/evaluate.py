"""Evaluate signal fidelity (r, TS-FID, band power) and retrieval (TRTR, TRTS, TSTR)."""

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
from decaf.evaluation.fidelity import (
    average_by_image,
    compute_band_power,
    compute_ts_fid,
    compute_ts_fid_split_half,
    overall_correlation,
    split_matched_halves,
)
from decaf.evaluation.retrieval import (
    AVERAGING_LEVELS,
    collect_predictions,
    retrieval_scores,
    wilcoxon_paired_test,
)
from decaf.io import TrialArchive, load_subject_split, write_json
from decaf.models.decoders import DecoderModule

log = logging.getLogger(__name__)
_K80 = 80
_MIN_HALF_SPLIT_REPS = 2


def _load_decoder(ckpt_path: Path, device: str) -> tuple[DecoderModule, str]:
    cfg = load_config(ckpt_path.parent / "config.yaml")
    mod = DecoderModule.load_from_checkpoint(ckpt_path, cfg=cfg, map_location=device, strict=True)
    return mod.to(device).eval(), str(cfg.target)


def _resolve_ckpt(pattern_or_path: str, subject: int) -> Path:
    resolved = Path(pattern_or_path.format(subject=subject))
    if resolved.is_dir():
        resolved = resolved / "best.ckpt"
    return resolved


def _evaluate_fidelity(
    args: argparse.Namespace,
    subj: int,
    real_arch: TrialArchive,
    fidelity_rows: list[dict[str, object]],
    band_rows: list[dict[str, object]],
) -> None:
    if args.synth_dir is not None:
        syn_arch = load_subject_split(args.synth_dir, subj, args.split)
        _, real_avg = average_by_image(real_arch.eeg, real_arch.stem)
        _, syn_avg = average_by_image(syn_arch.eeg, syn_arch.stem)
        r_val = overall_correlation(real_avg, syn_avg)
        _, counts = np.unique(real_arch.stem, return_counts=True)
        if np.array_equal(real_arch.stem, syn_arch.stem) and int(counts.min()) >= _MIN_HALF_SPLIT_REPS:
            ref_idx, ctrl_idx = split_matched_halves(real_arch.stem, subject=subj, seed=42)
            ts_fid = compute_ts_fid(real_arch.eeg[ref_idx], syn_arch.eeg[ctrl_idx])
        else:
            ts_fid = compute_ts_fid(real_arch.eeg, syn_arch.eeg)
        fidelity_rows.append({"subject": subj, "r": r_val, "ts_fid": ts_fid})
        log.info("sub-%02d fidelity (%s): r=%.4f, TS-FID=%.3f", subj, args.split, r_val, ts_fid)
        target_arch, arm_label = syn_arch, "synthetic"
    else:
        ts_fid_real = compute_ts_fid_split_half(real_arch.eeg, real_arch.stem, subject=subj, seed=42)
        fidelity_rows.append({"subject": subj, "r": float("nan"), "ts_fid": ts_fid_real})
        log.info("sub-%02d real split-half TS-FID (%s): %.3f", subj, args.split, ts_fid_real)
        target_arch, arm_label = real_arch, "real"

    if args.band_power:
        for k in (1, _K80):
            bp = compute_band_power(target_arch.eeg, target_arch.stem, sfreq=target_arch.sfreq, k=k)
            band_rows.append({"subject": subj, "arm": arm_label, "k": k, **bp})


def _evaluate_retrieval(
    args: argparse.Namespace,
    subj: int,
    real_dir: Path,
    retrieval_rows: list[dict[str, object]],
    base_rows: list[dict[str, object]],
) -> None:
    ckpt = _resolve_ckpt(args.decoder_ckpt, subj)
    dec, target_name = _load_decoder(ckpt, args.device)
    emb_store = load_embeddings(args.data_root / "embeddings", target_name)
    if args.eval_arm == "synthetic":
        if args.synth_dir is None:
            raise ValueError("--synth-dir is required when --eval-arm=synthetic.")
        arm_root = args.synth_dir
    else:
        arm_root = real_dir

    ds = EEGImageDataset.from_archives([(arm_root, subj, args.split, args.eval_arm)], emb_store)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    preds = collect_predictions(dec, loader, device=args.device)
    scores = retrieval_scores(preds, levels=args.levels)
    n_gallery = len(set(preds.filepath))
    for k, (top5, mean_rank) in scores.items():
        retrieval_rows.append(
            {"subject": subj, "k": k, "top5_pct": 100.0 * top5, "rel_rank_pct": 100.0 * mean_rank / n_gallery}
        )
    log.info(
        "sub-%02d retrieval (%s, %s): k=1 top5=%.2f%% rank=%.2f%% | k=80 top5=%.2f%% rank=%.2f%%",
        subj,
        args.eval_arm,
        args.split,
        100.0 * scores[1][0],
        100.0 * scores[1][1] / n_gallery,
        100.0 * scores[_K80][0] if _K80 in scores else float("nan"),
        100.0 * scores[_K80][1] / n_gallery if _K80 in scores else float("nan"),
    )

    if args.baseline_decoder_ckpt is not None:
        b_ckpt = _resolve_ckpt(args.baseline_decoder_ckpt, subj)
        b_dec, _ = _load_decoder(b_ckpt, args.device)
        b_preds = collect_predictions(b_dec, loader, device=args.device)
        b_scores = retrieval_scores(b_preds, levels=args.levels)
        for k, (top5, mean_rank) in b_scores.items():
            base_rows.append(
                {"subject": subj, "k": k, "top5_pct": 100.0 * top5, "rel_rank_pct": 100.0 * mean_rank / n_gallery}
            )


def _build_summary(
    args: argparse.Namespace,
    fidelity_rows: list[dict[str, object]],
    retrieval_rows: list[dict[str, object]],
    band_rows: list[dict[str, object]],
    base_rows: list[dict[str, object]],
) -> dict[str, object]:
    summary: dict[str, object] = {"split": args.split, "subjects": args.subjects}
    if fidelity_rows:
        fid_df = pd.DataFrame(fidelity_rows)
        fid_df.to_csv(args.out_dir / "fidelity_per_subject.csv", index=False)
        summary["fidelity"] = {
            "r_mean": float(fid_df["r"].mean()),
            "r_std": float(fid_df["r"].std(ddof=1)) if len(fid_df) > 1 else 0.0,
            "ts_fid_mean": float(fid_df["ts_fid"].mean()),
            "ts_fid_std": float(fid_df["ts_fid"].std(ddof=1)) if len(fid_df) > 1 else 0.0,
        }
    if retrieval_rows:
        ret_df = pd.DataFrame(retrieval_rows)
        ret_df.to_csv(args.out_dir / "retrieval_per_subject.csv", index=False)
        b_df = pd.DataFrame(base_rows) if base_rows else None
        ret_summary = {}
        for k, grp in ret_df.groupby("k"):
            entry = {
                "top5_mean": float(grp["top5_pct"].mean()),
                "top5_std": float(grp["top5_pct"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "rel_rank_mean": float(grp["rel_rank_pct"].mean()),
                "rel_rank_std": float(grp["rel_rank_pct"].std(ddof=1)) if len(grp) > 1 else 0.0,
            }
            if b_df is not None:
                b_grp = b_df[b_df["k"] == k].sort_values("subject")
                cur_grp = grp.sort_values("subject")
                entry["wilcoxon_p_top5"] = wilcoxon_paired_test(cur_grp["top5_pct"], b_grp["top5_pct"])
                entry["wilcoxon_p_rank"] = wilcoxon_paired_test(cur_grp["rel_rank_pct"], b_grp["rel_rank_pct"])
            ret_summary[str(k)] = entry
        summary["retrieval"] = ret_summary
    if band_rows:
        pd.DataFrame(band_rows).to_csv(args.out_dir / "bandpower_per_subject.csv", index=False)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--synth-dir", type=Path, default=None, help="Synthetic archive dir (for fidelity / TRTS)")
    parser.add_argument("--decoder-ckpt", type=str, default=None, help="Decoder checkpoint path or pattern with {subject:02d}")
    parser.add_argument("--baseline-decoder-ckpt", type=str, default=None, help="Optional real-only decoder for Wilcoxon test")
    parser.add_argument("--eval-arm", choices=["real", "synthetic"], default="real", help="Which EEG arm the decoder tests on")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--levels", type=int, nargs="+", default=list(AVERAGING_LEVELS))
    parser.add_argument("--band-power", action="store_true", help="Also compute Welch band power at k=1 and k=80")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    real_dir = args.data_root / "real"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fidelity_rows: list[dict[str, object]] = []
    retrieval_rows: list[dict[str, object]] = []
    band_rows: list[dict[str, object]] = []
    base_rows: list[dict[str, object]] = []

    for subj in args.subjects:
        real_arch = load_subject_split(real_dir, subj, args.split)
        _evaluate_fidelity(args, subj, real_arch, fidelity_rows, band_rows)
        if args.decoder_ckpt is not None:
            _evaluate_retrieval(args, subj, real_dir, retrieval_rows, base_rows)

    summary = _build_summary(args, fidelity_rows, retrieval_rows, band_rows, base_rows)
    write_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
