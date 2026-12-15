"""Trial archive I/O for preprocessed real and synthetic EEG epochs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from decaf.channels import CH_NAMES

SCHEMA_VERSION = 3


@dataclass
class TrialArchive:
    """In-memory view of one session's trial archive."""

    eeg: np.ndarray            # (N, C, T) float32
    stem: np.ndarray           # (N,) str
    category: np.ndarray       # (N,) str
    image_filepath: np.ndarray # (N,) str
    trigger_sec: np.ndarray    # (N,) float64
    onset_sec: np.ndarray      # (N,) float64
    rep_index: np.ndarray      # (N,) int32
    subject: int
    session: int
    split: str
    sfreq: float = 200.0
    epoch_start: float = -0.2
    epoch_duration: float = 1.0
    ch_names: tuple[str, ...] = tuple(CH_NAMES)


def archive_path(root: str | Path, subject: int, split: str, session: int) -> Path:
    return Path(root) / f"sub-{subject:02d}" / split / f"ses-{session:02d}_trials.npz"


def save_trial_archive(path: str | Path, archive: TrialArchive) -> Path:
    """Atomically write a compressed ``.npz`` trial archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            eeg=np.asarray(archive.eeg, dtype=np.float32),
            stem=np.asarray(archive.stem, dtype=str),
            category=np.asarray(archive.category, dtype=str),
            image_filepath=np.asarray(archive.image_filepath, dtype=str),
            trigger_sec=np.asarray(archive.trigger_sec, dtype=np.float64),
            onset_sec=np.asarray(archive.onset_sec, dtype=np.float64),
            rep_index=np.asarray(archive.rep_index, dtype=np.int32),
            subject=np.int32(archive.subject),
            session=np.int32(archive.session),
            split=np.str_(archive.split),
            sfreq=np.float64(archive.sfreq),
            epoch_start=np.float64(archive.epoch_start),
            epoch_duration=np.float64(archive.epoch_duration),
            ch_names=np.asarray(archive.ch_names, dtype=str),
            schema_version=np.int32(SCHEMA_VERSION),
        )
    tmp.replace(out)
    return out


def load_trial_archive(path: str | Path) -> TrialArchive:
    """Read one ``ses-YY_trials.npz`` archive into a :class:`TrialArchive`."""
    with np.load(Path(path), allow_pickle=False) as z:
        return TrialArchive(
            eeg=np.asarray(z["eeg"], dtype=np.float32),
            stem=np.asarray(z["stem"], dtype=str),
            category=np.asarray(z["category"], dtype=str),
            image_filepath=np.asarray(z["image_filepath"], dtype=str),
            trigger_sec=np.asarray(z["trigger_sec"], dtype=np.float64),
            onset_sec=np.asarray(z["onset_sec"], dtype=np.float64),
            rep_index=np.asarray(z["rep_index"], dtype=np.int32),
            subject=int(z["subject"]),
            session=int(z["session"]),
            split=str(z["split"]),
            sfreq=float(z["sfreq"]),
            epoch_start=float(z["epoch_start"]),
            epoch_duration=float(z["epoch_duration"]),
            ch_names=tuple(str(c) for c in z["ch_names"]),
        )


def list_subject_archives(root: str | Path, subject: int, split: str) -> list[Path]:
    """Return sorted ``ses-*_trials.npz`` files for ``(subject, split)``."""
    split_dir = Path(root) / f"sub-{subject:02d}" / split
    if not split_dir.exists():
        return []
    return sorted(split_dir.glob("ses-*_trials.npz"))


def load_subject_split(
    root: str | Path,
    subject: int,
    split: str,
    sessions: Sequence[int] | None = None,
) -> TrialArchive:
    """Concatenate all (or selected) session archives for a subject and split."""
    paths = list_subject_archives(root, subject, split)
    if sessions is not None:
        wanted = {f"ses-{int(s):02d}_trials.npz" for s in sessions}
        paths = [p for p in paths if p.name in wanted]
    if not paths:
        raise FileNotFoundError(f"No archives found under {Path(root) / f'sub-{subject:02d}' / split}")
    archives = [load_trial_archive(p) for p in paths]
    first = archives[0]
    return TrialArchive(
        eeg=np.concatenate([a.eeg for a in archives], axis=0),
        stem=np.concatenate([a.stem for a in archives], axis=0),
        category=np.concatenate([a.category for a in archives], axis=0),
        image_filepath=np.concatenate([a.image_filepath for a in archives], axis=0),
        trigger_sec=np.concatenate([a.trigger_sec for a in archives], axis=0),
        onset_sec=np.concatenate([a.onset_sec for a in archives], axis=0),
        rep_index=np.concatenate([a.rep_index for a in archives], axis=0),
        subject=first.subject,
        session=-1,
        split=first.split,
        sfreq=first.sfreq,
        epoch_start=first.epoch_start,
        epoch_duration=first.epoch_duration,
        ch_names=first.ch_names,
    )


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
