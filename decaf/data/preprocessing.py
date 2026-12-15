"""THINGS-EEG2 raw recording preprocessing and epoch export.

Preprocessing chain (identical for generators and evaluation decoders):
    1. Pick the 63 EEG channels in canonical :data:`~decaf.channels.CH_NAMES` order.
    2. Zero-phase notch filter at 50 Hz harmonics below Nyquist (up to 300 Hz).
    3. Band-pass filter [1.0, 75.0] Hz.
    4. Resample to 200.0 Hz.
    5. Per-channel ``RobustScaler`` fitted on the continuous session recording.
    6. Slice epochs spanning ``[-0.2, 0.8]`` s around stimulus onset (200 samples).
    7. Baseline correction using the 200 ms window immediately preceding each
       epoch window (``[-0.4, -0.2]`` s relative to stimulus onset, matching
       the ``[-0.2, 0.0]`` pre-window baseline convention).
    8. Clamp values to ``[-20.0, 20.0]`` standardized units.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mne
import numpy as np
from sklearn.preprocessing import RobustScaler

from decaf.channels import CH_NAMES
from decaf.data.splits import split_val_test_concepts
from decaf.io import TrialArchive, archive_path, save_trial_archive

log = logging.getLogger(__name__)


def _load_raw_recording(session_dir: Path, split: str) -> mne.io.BaseRaw:
    """Load an MNE Raw recording from ``raw_eeg_<split>_raw.fif`` or ``.npy``."""
    stem_name = "raw_eeg_training" if split == "train" else "raw_eeg_test"
    fif_path = session_dir / f"{stem_name}_raw.fif"
    if fif_path.exists():
        return mne.io.read_raw_fif(fif_path, preload=True, verbose=False)

    npy_path = session_dir / f"{stem_name}.npy"
    if not npy_path.exists():
        raise FileNotFoundError(
            f"Neither {fif_path} nor {npy_path} exists in {session_dir}."
        )
    out = np.load(npy_path, allow_pickle=True).item()
    ch_names = list(out["ch_names"])
    if "stim" in ch_names:
        ch_names[ch_names.index("stim")] = "STI101"
    info = mne.create_info(ch_names, sfreq=out["sfreq"], ch_types=out["ch_types"])
    with info._unlock():
        info["lowpass"] = out["lowpass"]
        info["highpass"] = out["highpass"]
    info.set_montage("standard_1020")
    return mne.io.RawArray(out["raw_eeg_data"], info, verbose=False)


def _preprocess_continuous_raw(
    raw: mne.io.BaseRaw,
    *,
    sfreq: float = 200.0,
    notch_hz: float = 50.0,
    l_freq: float = 1.0,
    h_freq: float = 75.0,
) -> tuple[np.ndarray, list[str]]:
    """Apply notch, bandpass, resample, and per-channel RobustScaler."""
    raw = raw.copy().pick(["eeg"])
    raw.load_data()

    # Notch filter harmonics up to min(Nyquist, 301) Hz
    nyq = raw.info["sfreq"] / 2.0
    notch_freqs = np.arange(notch_hz, min(nyq, 301.0), notch_hz).tolist()
    if notch_freqs:
        raw.notch_filter(notch_freqs, phase="zero", filter_length="auto", n_jobs=1, verbose=False)

    high = None if (h_freq is not None and h_freq >= raw.info["sfreq"] / 2.0) else h_freq
    raw.filter(l_freq, high, n_jobs=1, verbose=False)

    if float(raw.info["sfreq"]) != float(sfreq):
        raw.resample(float(sfreq), n_jobs=1, verbose=False)

    data = RobustScaler().fit_transform(raw._data.T).T.astype(np.float32)

    # Reorder channels to canonical CH_NAMES if needed
    if list(raw.ch_names) != CH_NAMES:
        idx_map = {name: i for i, name in enumerate(raw.ch_names)}
        missing = [c for c in CH_NAMES if c not in idx_map]
        if missing:
            raise ValueError(f"Recording missing canonical EEG channels: {missing}")
        data = data[[idx_map[c] for c in CH_NAMES]]

    return data, list(CH_NAMES)


def _extract_stimulus_events(
    raw: mne.io.BaseRaw,
    download_dir: Path,
    split: str,
) -> list[dict[str, Any]]:
    """Extract sorted stimulus triggers and image metadata for one recording."""
    meta_path = download_dir / "image_metadata.npy"
    metadata = np.load(meta_path, allow_pickle=True).item()
    concept_key = f"{split}_img_concepts"
    file_key = f"{split}_img_files"
    event_desc = {
        i + 1: f"{concept}/{basename}"
        for i, (concept, basename) in enumerate(
            zip(metadata[concept_key], metadata[file_key], strict=True)
        )
    }

    mne_events = mne.find_events(raw, stim_channel="STI101", verbose=False)
    annots = mne.annotations_from_events(
        events=mne_events,
        event_desc=event_desc,
        sfreq=raw.info["sfreq"],
        orig_time=raw.info["meas_date"],
    )
    image_folder = "training_images" if split == "train" else "test_images"
    events: list[dict[str, Any]] = []
    for onset, desc in zip(annots.onset, annots.description, strict=True):
        desc_str = str(desc)
        filepath = download_dir / image_folder / desc_str
        stem = filepath.stem
        category = "_".join(stem.split("_")[:-1])
        events.append(
            {
                "trigger_sec": float(onset),
                "stem": stem,
                "category": category,
                "image_filepath": str(filepath.resolve()),
            }
        )
    events.sort(key=lambda e: e["trigger_sec"])
    return events


def _slice_epochs(
    data: np.ndarray,
    events: list[dict[str, Any]],
    *,
    sfreq: float = 200.0,
    epoch_start: float = -0.2,
    epoch_duration: float = 1.0,
    baseline: tuple[float, float] = (-0.2, 0.0),
    clamp: float = 20.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Slice, baseline-correct, and clamp epochs from continuous session data.

    Note: ``baseline`` is defined relative to the start of the epoch window
    (``onset_sec = trigger_sec + epoch_start``). For ``baseline=(-0.2, 0.0)``
    and ``epoch_start=-0.2``, this averages the 200 ms immediately preceding the
    window ``[-0.4, -0.2]`` s relative to stimulus onset.
    """
    n_times = round(epoch_duration * sfreq)
    base_len = round((baseline[1] - baseline[0]) * sfreq)
    base_offset = round(baseline[0] * sfreq)

    epochs: list[np.ndarray] = []
    kept: list[dict[str, Any]] = []
    rep_counts: dict[str, int] = {}

    for ev in events:
        onset_sec = ev["trigger_sec"] + epoch_start
        i0 = round(onset_sec * sfreq)
        i1 = i0 + n_times
        if i0 < 0 or i1 > data.shape[1]:
            continue
        seg = data[:, i0:i1].copy()

        b0 = max(0, i0 + base_offset)
        b1 = max(0, b0 + base_len)
        if b1 > b0:
            seg = seg - data[:, b0:b1].mean(axis=1, keepdims=True)

        seg = np.clip(seg, -clamp, clamp).astype(np.float32)
        stem = ev["stem"]
        rep_idx = rep_counts.get(stem, 0)
        rep_counts[stem] = rep_idx + 1

        epochs.append(seg)
        kept.append({**ev, "onset_sec": onset_sec, "rep_index": rep_idx})

    return np.stack(epochs, axis=0), kept


def _build_archive(
    epochs: np.ndarray,
    events: list[dict[str, Any]],
    *,
    subject: int,
    session: int,
    split: str,
    ch_names: list[str],
    sfreq: float = 200.0,
    epoch_start: float = -0.2,
    epoch_duration: float = 1.0,
) -> TrialArchive:
    return TrialArchive(
        eeg=epochs,
        stem=np.array([e["stem"] for e in events], dtype=str),
        category=np.array([e["category"] for e in events], dtype=str),
        image_filepath=np.array([e["image_filepath"] for e in events], dtype=str),
        trigger_sec=np.array([e["trigger_sec"] for e in events], dtype=np.float64),
        onset_sec=np.array([e["onset_sec"] for e in events], dtype=np.float64),
        rep_index=np.array([e["rep_index"] for e in events], dtype=np.int32),
        subject=subject,
        session=session,
        split=split,
        sfreq=sfreq,
        epoch_start=epoch_start,
        epoch_duration=epoch_duration,
        ch_names=tuple(ch_names),
    )


def prepare_subject_data(
    raw_root: str | Path,
    out_root: str | Path,
    subject: int,
    *,
    sessions: tuple[int, ...] = (1, 2, 3, 4),
    sfreq: float = 200.0,
    val_test_seed: int = 42,
) -> dict[str, list[Path]]:
    """Preprocess all sessions for one THINGS-EEG2 subject into ``train``, ``val``, ``test``.

    ``raw_root`` should point to the THINGS-EEG2 download directory containing
    ``image_metadata.npy``, ``sub-XX/ses-YY/raw_eeg_*``, ``training_images/``,
    and ``test_images/`` (or its parent directory containing ``download/``).
    """
    raw_dir = Path(raw_root).expanduser().resolve()
    if not (raw_dir / "image_metadata.npy").exists() and (raw_dir / "download" / "image_metadata.npy").exists():
        raw_dir = raw_dir / "download"
    if not (raw_dir / "image_metadata.npy").exists():
        raise FileNotFoundError(f"Could not find image_metadata.npy under {raw_root}")

    out_dir = Path(out_root).expanduser().resolve()
    written: dict[str, list[Path]] = {"train": [], "val": [], "test": []}

    val_concepts: set[str] | None = None
    test_concepts: set[str] | None = None

    for session in sessions:
        ses_dir = raw_dir / f"sub-{subject:02d}" / f"ses-{session:02d}"

        # 1. Training recording
        train_raw = _load_raw_recording(ses_dir, "train")
        train_events = _extract_stimulus_events(train_raw, raw_dir, "train")
        train_data, ch_names = _preprocess_continuous_raw(train_raw, sfreq=sfreq)
        train_epochs, train_kept = _slice_epochs(train_data, train_events, sfreq=sfreq)
        train_arch = _build_archive(
            train_epochs, train_kept, subject=subject, session=session, split="train", ch_names=ch_names, sfreq=sfreq
        )
        p_train = save_trial_archive(archive_path(out_dir, subject, "train", session), train_arch)
        written["train"].append(p_train)

        # 2. Test recording -> split 50/50 by concept into val (100) and test (100)
        test_raw = _load_raw_recording(ses_dir, "test")
        test_events = _extract_stimulus_events(test_raw, raw_dir, "test")
        if val_concepts is None or test_concepts is None:
            val_concepts, test_concepts = split_val_test_concepts(
                [e["category"] for e in test_events], seed=val_test_seed
            )

        test_data, _ = _preprocess_continuous_raw(test_raw, sfreq=sfreq)
        all_test_epochs, all_test_kept = _slice_epochs(test_data, test_events, sfreq=sfreq)

        for split_name, concept_set in (("val", val_concepts), ("test", test_concepts)):
            mask = np.array([e["category"] in concept_set for e in all_test_kept], dtype=bool)
            sub_epochs = all_test_epochs[mask]
            sub_events = [e for e, m in zip(all_test_kept, mask, strict=True) if m]
            arch = _build_archive(
                sub_epochs, sub_events, subject=subject, session=session, split=split_name, ch_names=ch_names, sfreq=sfreq
            )
            p_eval = save_trial_archive(archive_path(out_dir, subject, split_name, session), arch)
            written[split_name].append(p_eval)

        log.info(
            "Prepared sub-%02d ses-%02d: train=%d, val=%d, test=%d trials",
            subject,
            session,
            len(train_epochs),
            int(sum(1 for e in all_test_kept if e["category"] in val_concepts)),
            int(sum(1 for e in all_test_kept if e["category"] in test_concepts)),
        )

    return written
