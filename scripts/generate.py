"""Generate synthetic EEG trials from DeCaF or any baseline model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import lightning as L
import numpy as np
import torch

from decaf.channels import CH_NAMES
from decaf.config import load_config
from decaf.data.embeddings import EmbeddingStore, load_embeddings
from decaf.data.splits import split_train_halves
from decaf.io import (
    TrialArchive,
    archive_path,
    list_subject_archives,
    load_trial_archive,
    save_trial_archive,
    write_json,
)
from decaf.models.baselines.berg import MultiRepeatLinearBaseline
from decaf.models.baselines.concept2brain import Concept2BrainModule
from decaf.models.baselines.jet import JetModule
from decaf.models.baselines.residual_noise import (
    load_noise_model,
    sample_residual_noise,
)
from decaf.models.decaf import DeCaFModule

log = logging.getLogger(__name__)
_THINGS_TRAIN_CONCEPTS = 1654


def _resolve_config(checkpoint: Path) -> Path:
    for candidate in (checkpoint.parent / "config.yaml", checkpoint.parent.parent / "config.yaml"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No config.yaml found in {checkpoint.parent} or {checkpoint.parent.parent}."
    )


def _load_generator(model_type: str, checkpoint: Path, device: str) -> L.LightningModule | None:
    if model_type in ("berg", "berg_n"):
        return None
    cfg = load_config(_resolve_config(checkpoint))
    if model_type == "decaf":
        mod = DeCaFModule.load_from_checkpoint(checkpoint, cfg=cfg, map_location=device, strict=False)
        return mod.to(device).eval()
    if model_type in ("c2b", "c2b_n"):
        mod = Concept2BrainModule.load_from_checkpoint(checkpoint, cfg=cfg, map_location=device)
        return mod.to(device).eval()
    if model_type == "jet":
        mod = JetModule.load_from_checkpoint(checkpoint, cfg=cfg, map_location=device)
        return mod.to(device).eval()
    raise ValueError(f"Unknown model_type={model_type!r}")


def _sample_batch(  # noqa: PLR0913
    args: argparse.Namespace,
    model: L.LightningModule | None,
    cond_np: np.ndarray,
    subject: int,
    *,
    berg_model: MultiRepeatLinearBaseline | None,
    noise_pair: tuple[np.ndarray, np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(cond_np)
    if args.model_type in ("berg", "berg_n"):
        if berg_model is None:
            raise RuntimeError("BERG model must be loaded for berg / berg_n generation.")
        out = berg_model.predict_mean(cond_np).astype(np.float32)
    else:
        if model is None:
            raise RuntimeError(f"Generator module missing for {args.model_type}.")
        cond_t = torch.from_numpy(np.ascontiguousarray(cond_np)).to(args.device)
        subj_t = torch.full((n,), subject - 1, dtype=torch.long, device=args.device)
        dtype_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if (args.device.startswith("cuda") and args.precision == "bf16")
            else torch.no_grad()
        )
        with torch.inference_mode(), dtype_ctx:
            if args.model_type in {"decaf", "jet"}:
                gen = model.sample(  # type: ignore[operator]
                    cond_t,
                    subject_ids=subj_t,
                    n_steps=args.n_steps,
                    guidance_scale=args.guidance_scale,
                )
            else:
                gen = model.sample(cond_t, subject_ids=subj_t)  # type: ignore[operator]
        out = gen.float().cpu().numpy()

    if args.model_type in ("berg_n", "c2b_n"):
        if noise_pair is None:
            raise RuntimeError("Residual noise model must be loaded for noisy generation.")
        mean, factor = noise_pair
        out = out + sample_residual_noise(mean, factor, n, out.shape[1], out.shape[2], rng)
    return out.astype(np.float32)


def _generate_things_split(
    args: argparse.Namespace,
    model: L.LightningModule | None,
    emb_store: EmbeddingStore,
    subjects: list[int],
    splits: list[str],
) -> None:
    real_dir = args.data_root / "real"
    half1_categories: set[str] | None = None
    if "train_half1" in splits:
        first_paths = list_subject_archives(real_dir, subjects[0], "train")
        cats = np.concatenate([load_trial_archive(p).category for p in first_paths])
        n_cats = len(set(map(str, cats)))
        if n_cats < _THINGS_TRAIN_CONCEPTS:
            log.warning(
                "Only %d training concepts found for sub-%02d (expected %d across all 4 sessions); "
                "train_half1 concept split will differ from the full-session 50/50 split.",
                n_cats,
                subjects[0],
                _THINGS_TRAIN_CONCEPTS,
            )
        half1_categories, _ = split_train_halves(cats, seed=42)

    for subject in subjects:
        berg_model = (
            MultiRepeatLinearBaseline.load(args.checkpoint / f"subject-{subject:02d}.joblib")
            if args.model_type in ("berg", "berg_n")
            else None
        )
        noise_pair = (
            load_noise_model(args.noise_dir, subject)
            if args.model_type in ("berg_n", "c2b_n")
            else None
        )
        rng = np.random.default_rng(args.seed + subject)

        for split_req in splits:
            src_split = "train" if split_req == "train_half1" else split_req
            out_split = "train" if split_req == "train_half1" else split_req
            for path in list_subject_archives(real_dir, subject, src_split):
                arch = load_trial_archive(path)
                out_path = archive_path(args.out_dir, subject, out_split, arch.session)
                if args.skip_existing and out_path.exists():
                    log.info("Skipping existing %s", out_path)
                    continue
                if split_req == "train_half1":
                    if half1_categories is None:
                        raise RuntimeError("half1_categories must be populated for train_half1.")
                    mask = np.array([str(c) in half1_categories for c in arch.category], dtype=bool)
                    stems = arch.stem[mask]
                    categories = arch.category[mask]
                    filepaths = arch.image_filepath[mask]
                    trig = arch.trigger_sec[mask]
                    onset = arch.onset_sec[mask]
                    rep = arch.rep_index[mask]
                else:
                    stems, categories, filepaths = arch.stem, arch.category, arch.image_filepath
                    trig, onset, rep = arch.trigger_sec, arch.onset_sec, arch.rep_index

                cond_all = emb_store.lookup(stems)
                gen_chunks = [
                    _sample_batch(
                        args,
                        model,
                        cond_all[lo : lo + args.batch_size],
                        subject,
                        berg_model=berg_model,
                        noise_pair=noise_pair,
                        rng=rng,
                    )
                    for lo in range(0, len(cond_all), args.batch_size)
                ]
                syn_eeg = np.concatenate(gen_chunks, axis=0)
                out_arch = TrialArchive(
                    eeg=syn_eeg,
                    stem=stems,
                    category=categories,
                    image_filepath=filepaths,
                    trigger_sec=trig,
                    onset_sec=onset,
                    rep_index=rep,
                    subject=subject,
                    session=arch.session,
                    split=out_split,
                    sfreq=arch.sfreq,
                    epoch_start=arch.epoch_start,
                    epoch_duration=arch.epoch_duration,
                    ch_names=arch.ch_names,
                )
                save_trial_archive(out_path, out_arch)
                log.info("Generated %s sub-%02d %s ses-%02d (%d trials)", args.model_type, subject, out_split, arch.session, len(syn_eeg))


def _generate_imagenet(args: argparse.Namespace, model: L.LightningModule | None, subjects: list[int]) -> None:
    manifest = json.loads((args.imagenet_dir / "manifest.json").read_text(encoding="utf-8"))
    emb_store = load_embeddings(args.imagenet_dir / "embeddings", "dinov2")
    stems = np.asarray(manifest["stems"], dtype=str)
    wnids = np.asarray(manifest["wnids"], dtype=str)
    filepaths = np.asarray(manifest["filepaths"], dtype=str)
    cond_all = emb_store.lookup(stems)

    for subject in subjects:
        berg_model = (
            MultiRepeatLinearBaseline.load(args.checkpoint / f"subject-{subject:02d}.joblib")
            if args.model_type in ("berg", "berg_n")
            else None
        )
        noise_pair = (
            load_noise_model(args.noise_dir, subject)
            if args.model_type in ("berg_n", "c2b_n")
            else None
        )
        rng = np.random.default_rng(args.seed + 1000 + subject)
        for draw in range(args.draws_per_image):
            out_path = archive_path(args.out_dir, subject, "train", draw + 1)
            if args.skip_existing and out_path.exists():
                log.info("Skipping existing %s", out_path)
                continue
            gen_chunks = [
                _sample_batch(
                    args,
                    model,
                    cond_all[lo : lo + args.batch_size],
                    subject,
                    berg_model=berg_model,
                    noise_pair=noise_pair,
                    rng=rng,
                )
                for lo in range(0, len(cond_all), args.batch_size)
            ]
            syn_eeg = np.concatenate(gen_chunks, axis=0)
            n = len(syn_eeg)
            out_arch = TrialArchive(
                eeg=syn_eeg,
                stem=stems,
                category=wnids,
                image_filepath=filepaths,
                trigger_sec=np.arange(n, dtype=np.float64),
                onset_sec=np.arange(n, dtype=np.float64) - 0.2,
                rep_index=np.full(n, draw, dtype=np.int32),
                subject=subject,
                session=draw + 1,
                split="train",
                ch_names=tuple(CH_NAMES),
            )
            save_trial_archive(out_path, out_arch)
            log.info("Generated ImageNet %s sub-%02d draw %d/%d (%d trials)", args.model_type, subject, draw + 1, args.draws_per_image, n)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", choices=["decaf", "berg", "c2b", "jet", "berg_n", "c2b_n"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint file (or directory for BERG)")
    parser.add_argument("--noise-dir", type=Path, default=None, help="Noise model dir for berg_n / c2b_n")
    parser.add_argument("--data-root", type=Path, default=Path("data/things_eeg2"))
    parser.add_argument("--imagenet-dir", type=Path, default=None, help="Required when --splits includes imagenet")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        choices=["val", "test", "train", "train_half1", "imagenet"],
    )
    parser.add_argument("--draws-per-image", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true", help="Skip sessions/draws whose output archive already exists.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.model_type in ("berg_n", "c2b_n") and args.noise_dir is None:
        parser.error("--noise-dir is required for berg_n / c2b_n")
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    torch.manual_seed(args.seed)
    model = _load_generator(args.model_type, args.checkpoint, args.device)

    things_splits = [s for s in args.splits if s != "imagenet"]
    if things_splits:
        emb_store = load_embeddings(args.data_root / "embeddings", "dinov2")
        _generate_things_split(args, model, emb_store, args.subjects, things_splits)
    if "imagenet" in args.splits:
        if args.imagenet_dir is None:
            parser.error("--imagenet-dir is required when generating imagenet")
        _generate_imagenet(args, model, args.subjects)

    write_json(
        args.out_dir / "generation_info.json",
        {
            "model_type": args.model_type,
            "checkpoint": str(args.checkpoint),
            "splits": args.splits,
            "subjects": args.subjects,
            "n_steps": args.n_steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
        },
    )


if __name__ == "__main__":
    main()
