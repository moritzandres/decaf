"""THINGS-EEG2 63-channel montage geometry and scalp regions."""

from __future__ import annotations

from functools import lru_cache

import mne
import numpy as np
import torch

#: Anatomical scalp regions (63-channel 10-10 EASYCAP).
REGIONS: dict[str, list[str]] = {
    "Frontal": [
        "Fp1", "F3", "F7", "F4", "F8", "Fp2", "AF7", "AF3",
        "AFz", "F1", "F5", "F6", "F2", "AF4", "AF8",
    ],
    "Temporal Left": ["FT9", "T7", "TP9", "FT7", "TP7"],
    "Temporal Right": ["TP10", "T8", "FT10", "TP8", "FT8"],
    "Central": [
        "FC5", "FC1", "C3", "Cz", "C4", "FC6", "FC2",
        "FC3", "FCz", "C1", "C5", "C6", "C2", "FC4",
    ],
    "Parietal": [
        "CP5", "CP1", "Pz", "P3", "P7", "P4", "P8", "CP6",
        "CP2", "CP3", "P1", "P5", "P6", "P2", "CPz", "CP4",
    ],
    "Occipital": ["O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8"],
}

#: Standard THINGS-EEG2 channel order (63 recording channels).
CH_NAMES: list[str] = [
    "Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1",
    "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2",
    "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2", "AF7", "AF3",
    "AFz", "F1", "F5", "FT7", "FC3", "FCz", "C1", "C5", "TP7", "CP3", "P1",
    "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6", "P2", "CPz", "CP4", "TP8",
    "C6", "C2", "FC4", "FT8", "F6", "F2", "AF4", "AF8",
]

CH_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CH_NAMES)}


def region_channel_indices(region: str, ch_names: list[str] | None = None) -> np.ndarray:
    """Return channel indices belonging to a scalp region."""
    names = ch_names if ch_names is not None else CH_NAMES
    lookup = {name: idx for idx, name in enumerate(names)}
    return np.asarray([lookup[ch] for ch in REGIONS[region] if ch in lookup], dtype=int)


@lru_cache(maxsize=1)
def _standard_1005_positions() -> dict[str, np.ndarray]:
    montage_name = (
        "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    )
    montage = mne.channels.make_standard_montage(montage_name)
    return dict(montage.get_positions()["ch_pos"])


def channel_positions_3d(ch_names: list[str] | None = None) -> torch.Tensor:
    """3D electrode coordinates for ``ch_names`` in meters (MNE head frame).

    Returns:
        Float32 tensor of shape ``(len(ch_names), 3)``.
    """
    names = ch_names if ch_names is not None else CH_NAMES
    pos_by_name = _standard_1005_positions()
    missing = [name for name in names if name not in pos_by_name]
    if missing:
        raise ValueError(f"No standard_1005 montage position for channels: {missing}")
    positions = np.stack([pos_by_name[name] for name in names])
    return torch.from_numpy(positions).float()
