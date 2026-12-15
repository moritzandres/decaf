"""Signal fidelity metrics: repetition-averaged correlation r, TS-FID, and band power."""

from __future__ import annotations

import zlib

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from scipy.signal import welch

FEATURE_BINS = 256
SPATIAL_BINS = 4
MAX_FREQUENCY_RATIO = 0.5
MIN_SAMPLES = 2
STD_FLOOR = 1e-6
SINGULAR_OFFSET = 1e-6
WELCH_NPERSEG = 125
_NDIM_3D = 3
_FULL_COVERAGE = 100.0

BANDS: dict[str, tuple[float, float]] = {
    "Delta (1-4 Hz)": (1.0, 4.0),
    "Theta (4-8 Hz)": (4.0, 8.0),
    "Alpha (8-12 Hz)": (8.0, 12.0),
    "Beta (12-30 Hz)": (12.0, 30.0),
    "Gamma (30-75 Hz)": (30.0, 75.0),
    "Total (1-75 Hz)": (1.0, 75.0),
}


def overall_correlation(real_avg: np.ndarray, gen_avg: np.ndarray) -> float:
    """Pearson correlation ``r`` pooling channels and timepoints per image (Eq. 8)."""
    if real_avg.shape != gen_avg.shape or real_avg.ndim != _NDIM_3D:
        raise ValueError(f"Expected matching (N, C, T) arrays, got {real_avg.shape} vs {gen_avg.shape}")
    n_img = real_avg.shape[0]
    a = real_avg.reshape(n_img, -1).astype(np.float64)
    b = gen_avg.reshape(n_img, -1).astype(np.float64)
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    num = (a_c * b_c).sum(axis=1)
    denom = np.sqrt((a_c**2).sum(axis=1) * (b_c**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = num / denom
    corr[denom == 0] = np.nan
    return float(np.nanmean(corr))


def compute_ts_fid_features(eeg: torch.Tensor) -> np.ndarray:
    """Map ``(N, C, T)`` EEG to standardized 200-D spectral features for TS-FID."""
    freq = torch.fft.rfft(eeg.detach().to(torch.float64), dim=-1).abs()
    max_freq = max(1, int(freq.shape[-1] * MAX_FREQUENCY_RATIO))
    freq = freq[..., :max_freq]

    freq = F.adaptive_avg_pool1d(freq, min(FEATURE_BINS, freq.shape[-1]))
    if freq.shape[1] > SPATIAL_BINS:
        freq = F.adaptive_avg_pool1d(freq.permute(0, 2, 1), SPATIAL_BINS).permute(0, 2, 1)

    features = torch.log1p(freq.reshape(freq.shape[0], -1))
    mean = features.mean(dim=1, keepdim=True)
    std = features.std(dim=1, keepdim=True).clamp_min(STD_FLOOR)
    return ((features - mean) / std).cpu().numpy()


def frechet_distance(real_features: np.ndarray, test_features: np.ndarray) -> float:
    """Fréchet distance between Gaussians fitted to two feature sets (Eq. 9)."""
    r = np.asarray(real_features, dtype=np.float64)
    g = np.asarray(test_features, dtype=np.float64)
    mu_r, cov_r = r.mean(axis=0), np.cov(r, rowvar=False)
    mu_g, cov_g = g.mean(axis=0), np.cov(g, rowvar=False)
    diff = mu_r - mu_g
    covmean = linalg.sqrtm(cov_r.dot(cov_g))
    if not np.isfinite(covmean).all():
        offset = np.eye(cov_r.shape[0]) * SINGULAR_OFFSET
        covmean = linalg.sqrtm((cov_r + offset).dot(cov_g + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(cov_r + cov_g - 2.0 * covmean))


def compute_ts_fid(real_eeg: torch.Tensor | np.ndarray, test_eeg: torch.Tensor | np.ndarray) -> float:
    """Time-Series Fréchet Inception Distance between real and synthetic single trials."""
    real_t = torch.as_tensor(real_eeg)
    test_t = torch.as_tensor(test_eeg)
    if real_t.shape[1:] != test_t.shape[1:]:
        raise ValueError(f"Shape mismatch: real {tuple(real_t.shape[1:])} vs test {tuple(test_t.shape[1:])}")
    if real_t.shape[0] < MIN_SAMPLES or test_t.shape[0] < MIN_SAMPLES:
        raise ValueError(f"Need >= {MIN_SAMPLES} trials per arm, got {real_t.shape[0]} and {test_t.shape[0]}")
    return frechet_distance(compute_ts_fid_features(real_t), compute_ts_fid_features(test_t))


def split_matched_halves(
    stems: np.ndarray,
    *,
    subject: int = 1,
    seed: int = 42,
    n_reps: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint ``(ref_idx, ctrl_idx)`` repetition halves matched per image."""
    unique_stems = sorted(set(stems.tolist()))
    if n_reps is None:
        n_reps = min(int((stems == s).sum()) for s in unique_stems) // 2
    if n_reps < 1:
        raise ValueError(f"Need at least 2 repetitions per image, got n_reps={n_reps}.")

    ref: list[np.ndarray] = []
    ctrl: list[np.ndarray] = []
    for s in unique_stems:
        idx = np.flatnonzero(stems == s)
        rng = np.random.default_rng([int(seed), int(subject), zlib.crc32(str(s).encode("utf-8"))])
        perm = rng.permutation(len(idx))
        ref.append(idx[perm[:n_reps]])
        ctrl.append(idx[perm[n_reps : 2 * n_reps]])
    return np.concatenate(ref), np.concatenate(ctrl)


def compute_ts_fid_split_half(
    eeg: np.ndarray,
    stems: np.ndarray,
    *,
    subject: int = 1,
    seed: int = 42,
    n_reps: int | None = None,
) -> float:
    """Real-vs-real reference TS-FID between two disjoint matched halves."""
    ref_idx, ctrl_idx = split_matched_halves(stems, subject=subject, seed=seed, n_reps=n_reps)
    return compute_ts_fid(eeg[ref_idx], eeg[ctrl_idx])


def average_by_image(
    eeg: np.ndarray,
    stems: np.ndarray,
    *,
    balance_reps: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``(N, C, T)`` trials per unique image stem, returning ``(sorted_stems, avg_eeg)``."""
    unique_stems, inverse, counts = np.unique(stems, return_inverse=True, return_counts=True)
    if balance_reps:
        min_reps = int(counts.min())
        avg = np.stack([eeg[stems == s][:min_reps].mean(axis=0, dtype=np.float64) for s in unique_stems])
        return unique_stems, avg.astype(np.float32)
    sums = np.zeros((len(unique_stems), *eeg.shape[1:]), dtype=np.float64)
    np.add.at(sums, inverse, eeg)
    return unique_stems, (sums / counts[:, None, None]).astype(np.float32)


def compute_band_power(  # noqa: PLR0913
    eeg: np.ndarray,
    stems: np.ndarray | None = None,
    *,
    sfreq: float = 200.0,
    k: int = 1,
    sample_cap: int = 50_000,
    seed: int = 0,
    coverage: float = 99.0,
) -> dict[str, float]:
    """Log10 Welch power per Hz per band (Table 8 / Figure 5).

    If ``k > 1``, trials are first averaged in chunks of ``k`` repetitions per
    image stem (requiring ``stems``).
    """
    if k > 1:
        if stems is None:
            raise ValueError("stems must be provided when k > 1.")
        chunks: list[np.ndarray] = []
        for stem in np.unique(stems):
            idx = np.flatnonzero(stems == stem)
            n_groups = len(idx) // k
            chunks.extend(
                eeg[idx[g * k : (g + 1) * k]].mean(axis=0) for g in range(n_groups)
            )
        trials = np.stack(chunks, axis=0)
    else:
        trials = eeg

    n_trials, n_chans, n_times = trials.shape
    total_pairs = n_trials * n_chans
    if total_pairs > sample_cap:
        sel = np.random.default_rng(seed).choice(total_pairs, sample_cap, replace=False)
        epochs = trials[sel // n_chans, sel % n_chans]
    else:
        epochs = trials.reshape(total_pairs, n_times)

    freqs, psd = welch(epochs.astype(np.float64), fs=sfreq, nperseg=min(WELCH_NPERSEG, n_times), axis=-1)
    df = float(freqs[1] - freqs[0])

    out: dict[str, float] = {}
    tail = (100.0 - coverage) / 2.0
    for band, (fmin, fmax) in BANDS.items():
        mask = (freqs >= fmin) & (freqs <= fmax)
        power = (psd[:, mask].sum(axis=-1) * df) / (fmax - fmin)
        pos = power[power > 0]
        logp = np.log10(pos)
        if coverage < _FULL_COVERAGE and len(logp) > 0:
            lo, hi = np.percentile(logp, [tail, _FULL_COVERAGE - tail])
            logp = logp[(logp >= lo) & (logp <= hi)]
        out[band] = float(logp.mean())
    return out
