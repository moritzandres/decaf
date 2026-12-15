"""PyTorch Dataset and samplers for THINGS-EEG2 and synthetic augmentation."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from decaf.data.embeddings import EmbeddingStore
from decaf.io import TrialArchive, list_subject_archives, load_trial_archive

log = logging.getLogger(__name__)


class EEGImageDataset(Dataset):
    """Dataset yielding ``(eeg, cond, subject_id, stem, origin)`` dicts.

    Combines one or more ``(root, subject, split, origin)`` trial archive groups
    with one or more :class:`~decaf.data.embeddings.EmbeddingStore` instances.
    """

    def __init__(
        self,
        eegs: np.ndarray,
        stems: np.ndarray,
        categories: np.ndarray,
        filepaths: np.ndarray,
        subject_ids: np.ndarray,
        origins: np.ndarray,
        embeddings: EmbeddingStore | Sequence[EmbeddingStore],
        target_mean: np.ndarray | None = None,
        target_std: np.ndarray | None = None,
    ) -> None:
        self.eegs = eegs
        self.stems = stems
        self.categories = categories
        self.filepaths = filepaths
        self.subject_ids = subject_ids.astype(np.int64, copy=False)
        self.origins = origins
        stores = [embeddings] if isinstance(embeddings, EmbeddingStore) else list(embeddings)
        self.stores = stores
        self.target_mean = None if target_mean is None else np.asarray(target_mean, dtype=np.float32)
        self.target_std = None if target_std is None else np.asarray(target_std, dtype=np.float32)

        # Pre-resolve stem -> (store_idx, row_idx) once for O(1) __getitem__
        store_idx = np.empty(len(self.stems), dtype=np.int32)
        row_idx = np.empty(len(self.stems), dtype=np.int64)
        for i, stem in enumerate(self.stems):
            s_str = str(stem)
            found = False
            for k, store in enumerate(self.stores):
                pos = store.stem_to_idx.get(s_str)
                if pos is not None:
                    store_idx[i] = k
                    row_idx[i] = pos
                    found = True
                    break
            if not found:
                raise KeyError(f"Stem {s_str!r} not found in any provided EmbeddingStore.")
        self._store_idx = store_idx
        self._row_idx = row_idx

    @classmethod
    def from_archives(
        cls,
        sources: Sequence[tuple[str | Path, int, str, str]],
        embeddings: EmbeddingStore | Sequence[EmbeddingStore],
        *,
        sessions: Sequence[int] | None = None,
        allowed_categories: set[str] | None = None,
        target_mean: np.ndarray | None = None,
        target_std: np.ndarray | None = None,
    ) -> EEGImageDataset:
        """Build from a list of ``(root, subject, split, origin)`` specifications."""
        eeg_parts: list[np.ndarray] = []
        stem_parts: list[np.ndarray] = []
        cat_parts: list[np.ndarray] = []
        fp_parts: list[np.ndarray] = []
        subj_parts: list[np.ndarray] = []
        orig_parts: list[np.ndarray] = []

        wanted_ses = None if sessions is None else {f"ses-{int(s):02d}_trials.npz" for s in sessions}
        for root, subject, split, origin in sources:
            paths = list_subject_archives(root, subject, split)
            if wanted_ses is not None:
                paths = [p for p in paths if p.name in wanted_ses]
            if not paths:
                raise FileNotFoundError(
                    f"No archives for sub-{subject:02d}/{split} under {root}"
                )
            for p in paths:
                arch: TrialArchive = load_trial_archive(p)
                if allowed_categories is not None:
                    mask = np.array([str(c) in allowed_categories for c in arch.category], dtype=bool)
                    if not mask.any():
                        continue
                    eeg = arch.eeg[mask]
                    stem = arch.stem[mask]
                    cat = arch.category[mask]
                    fp = arch.image_filepath[mask]
                else:
                    eeg, stem, cat, fp = arch.eeg, arch.stem, arch.category, arch.image_filepath

                n = len(eeg)
                eeg_parts.append(eeg)
                stem_parts.append(stem)
                cat_parts.append(cat)
                fp_parts.append(fp)
                subj_parts.append(np.full(n, subject - 1, dtype=np.int64))
                orig_parts.append(np.full(n, origin, dtype=object))

        return cls(
            eegs=np.concatenate(eeg_parts, axis=0),
            stems=np.concatenate(stem_parts, axis=0),
            categories=np.concatenate(cat_parts, axis=0),
            filepaths=np.concatenate(fp_parts, axis=0),
            subject_ids=np.concatenate(subj_parts, axis=0),
            origins=np.concatenate(orig_parts, axis=0),
            embeddings=embeddings,
            target_mean=target_mean,
            target_std=target_std,
        )

    def subset(self, indices: np.ndarray) -> EEGImageDataset:
        """Return a view restricted to ``indices``."""
        return EEGImageDataset(
            eegs=self.eegs[indices],
            stems=self.stems[indices],
            categories=self.categories[indices],
            filepaths=self.filepaths[indices],
            subject_ids=self.subject_ids[indices],
            origins=self.origins[indices],
            embeddings=self.stores,
            target_mean=self.target_mean,
            target_std=self.target_std,
        )

    def __len__(self) -> int:
        return len(self.eegs)

    def __getitem__(self, idx: int) -> dict[str, object]:
        cond = np.array(
            self.stores[self._store_idx[idx]].features[self._row_idx[idx]],
            dtype=np.float32,
            copy=True,
        )
        if self.target_mean is not None and self.target_std is not None:
            cond = (cond - self.target_mean) / self.target_std
        return {
            "eeg": torch.from_numpy(np.array(self.eegs[idx], dtype=np.float32, copy=True)),
            "cond": torch.from_numpy(cond),
            "subject_id": int(self.subject_ids[idx]),
            "stem": str(self.stems[idx]),
            "category": str(self.categories[idx]),
            "filepath": str(self.filepaths[idx]),
            "origin": str(self.origins[idx]),
        }


class RealPassSampler(Sampler[int]):
    """TRTR-protocol sampler: every real trial once per epoch + synthetic share without replacement."""

    def __init__(
        self,
        origins: np.ndarray,
        synthetic_share: float | None = None,
        seed: int = 42,
    ) -> None:
        is_syn = origins == "synthetic"
        self.real = np.flatnonzero(~is_syn)
        self.synthetic = np.flatnonzero(is_syn)
        if len(self.real) == 0:
            raise ValueError("RealPassSampler requires at least one real trial.")
        if len(self.synthetic) == 0:
            self.n_draws = 0
        else:
            if synthetic_share is None or not 0.0 < synthetic_share < 1.0:
                raise ValueError(f"synthetic_share must be in (0, 1), got {synthetic_share!r}")
            self.n_draws = round(len(self.real) * synthetic_share / (1.0 - synthetic_share))
            if self.n_draws > len(self.synthetic):
                raise ValueError(
                    f"Requested {self.n_draws} synthetic draws without replacement, "
                    f"but pool only has {len(self.synthetic)}."
                )
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.real) + self.n_draws

    def __iter__(self) -> Iterator[int]:
        if self.n_draws > 0:
            picked = self.synthetic[torch.randperm(len(self.synthetic), generator=self.generator)[: self.n_draws].numpy()]
            epoch = np.concatenate([self.real, picked])
        else:
            epoch = self.real
        order = torch.randperm(len(epoch), generator=self.generator).numpy()
        return iter(epoch[order].tolist())


class MixtureSampler(Sampler[int]):
    """Fixed-budget weighted sampler (used for Appendix A.6 reconstruction decoders)."""

    def __init__(
        self,
        origins: np.ndarray,
        num_samples: int,
        synthetic_share: float | None = None,
        seed: int = 42,
    ) -> None:
        is_syn = origins == "synthetic"
        n_syn = int(is_syn.sum())
        n_real = int((~is_syn).sum())
        if n_real == 0:
            raise ValueError("MixtureSampler requires at least one real trial.")
        if n_syn == 0:
            weights = np.full(len(origins), 1.0 / n_real, dtype=np.float64)
        else:
            if synthetic_share is None or not 0.0 < synthetic_share < 1.0:
                raise ValueError(f"synthetic_share must be in (0, 1), got {synthetic_share!r}")
            weights = np.empty(len(origins), dtype=np.float64)
            weights[is_syn] = synthetic_share / n_syn
            weights[~is_syn] = (1.0 - synthetic_share) / n_real
        self.num_samples = int(num_samples)
        self._sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=self.num_samples,
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        return iter(self._sampler)


def scaled_budget(n_real_trials: int, budget_multiplier: float = 1.5) -> int:
    """Fixed sample count per epoch for :class:`MixtureSampler`."""
    return int(math.ceil(n_real_trials * budget_multiplier))
