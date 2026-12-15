"""Deterministic dataset splits matching the experimental protocol."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.model_selection import train_test_split

TRAIN_SESSIONS: tuple[int, ...] = (1, 3, 4)
VAL_SESSIONS: tuple[int, ...] = (2,)
ALL_TRAIN_SESSIONS: tuple[int, ...] = (1, 2, 3, 4)


def split_val_test_concepts(
    categories: Iterable[str],
    *,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Split the 200 THINGS-EEG2 test concepts 50/50 into 100 val and 100 test concepts."""
    unique = sorted(set(str(c) for c in categories))
    val_c, test_c = train_test_split(unique, test_size=0.5, random_state=seed)
    return set(val_c), set(test_c)


def split_train_halves(
    categories: Iterable[str],
    *,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Split the 1,654 training concepts 50/50 into ``half1`` and ``half2`` (827 each)."""
    unique = sorted(set(str(c) for c in categories))
    h1, h2 = train_test_split(unique, test_size=0.5, random_state=seed)
    return set(h1), set(h2)


def split_trtr_sessions() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(train_sessions, val_sessions)`` for TRTR & augmentation decoders."""
    return TRAIN_SESSIONS, VAL_SESSIONS


def split_tstr_trials(
    n_trials: int,
    *,
    valid_ratio: float = 0.2,
    seed: int = 33,
) -> tuple[np.ndarray, np.ndarray]:
    """Split synthetic training trials into train/val indices for TSTR decoders."""
    indices = np.arange(n_trials)
    train_idx, val_idx = train_test_split(indices, test_size=valid_ratio, random_state=seed)
    return np.sort(train_idx), np.sort(val_idx)


def split_generator_val_trials(
    stems: np.ndarray,
    *,
    valid_ratio: float = 0.1,
    seed: int = 33,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out 10% of generator training images for internal generator validation."""
    unique_stems = sorted(set(str(s) for s in stems))
    _, val_stems = train_test_split(unique_stems, test_size=valid_ratio, random_state=seed)
    val_set = set(val_stems)
    is_val = np.array([str(s) in val_set for s in stems], dtype=bool)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)
