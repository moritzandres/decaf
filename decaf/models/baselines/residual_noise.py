"""Full-covariance Gaussian residual noise models for BERG+N and C2B+N baselines."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def fit_residual_covariance(
    residuals: np.ndarray,
    *,
    chunk: int = 4096,
    zero_mean: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit ``N(0, S_s)`` (or ``N(m_s, S_s)``) factor ``L`` (``L @ L.T == S_s``).

    Args:
        residuals: Training residuals ``(N, C, T)`` = ``real - pred``.
        chunk: Chunk size for covariance accumulation.
        zero_mean: If True (paper BERG+N / C2B+N), return zero mean vector.

    Returns:
        ``(mean_flat, factor_L, stats)`` where ``mean_flat`` is ``(C*T,)`` and
        ``factor_L`` is ``(C*T, C*T)`` float32.
    """
    flat = residuals.reshape(len(residuals), -1)
    sample_mean = flat.mean(axis=0, dtype=np.float64)
    d = flat.shape[1]
    cov = np.zeros((d, d), dtype=np.float64)
    for i in range(0, len(flat), chunk):
        x = flat[i : i + chunk].astype(np.float64) - sample_mean
        cov += x.T @ x
    cov /= len(flat) - 1

    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    cum = np.cumsum(evals) / evals.sum()
    factor = (evecs * np.sqrt(evals)).astype(np.float32)
    mean_out = np.zeros(d, dtype=np.float32) if zero_mean else sample_mean.astype(np.float32)

    stats = {
        "n_samples": float(len(flat)),
        "dim": float(d),
        "trace": float(evals.sum()),
        "n_eig_99pct": float(np.searchsorted(cum, 0.99) + 1),
        "n_eig_999pct": float(np.searchsorted(cum, 0.999) + 1),
    }
    return mean_out, factor, stats


def save_noise_model(
    out_dir: str | Path,
    subject: int,
    mean: np.ndarray,
    factor: np.ndarray,
) -> Path:
    """Save ``sub-XX_mean.npy`` and ``sub-XX_factor.npy`` under ``out_dir``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    mean_path = root / f"sub-{subject:02d}_mean.npy"
    factor_path = root / f"sub-{subject:02d}_factor.npy"
    np.save(mean_path, mean.astype(np.float32))
    np.save(factor_path, factor.astype(np.float32))
    return factor_path


def load_noise_model(model_dir: str | Path, subject: int) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(mean, factor)`` for one subject."""
    root = Path(model_dir)
    mean = np.load(root / f"sub-{subject:02d}_mean.npy")
    factor = np.load(root / f"sub-{subject:02d}_factor.npy", mmap_mode="r")
    return mean, factor


def sample_residual_noise(  # noqa: PLR0913, PLR0917
    mean: np.ndarray,
    factor: np.ndarray,
    n_trials: int,
    n_channels: int,
    n_times: int,
    rng: np.random.Generator,
    chunk: int = 2048,
) -> np.ndarray:
    """Draw ``n_trials`` independent spatio-temporal Gaussian noise trials ``(N, C, T)``."""
    out = np.empty((n_trials, mean.shape[0]), dtype=np.float32)
    factor_arr = np.asarray(factor)
    for lo in range(0, n_trials, chunk):
        m = min(chunk, n_trials - lo)
        z = rng.standard_normal((m, factor_arr.shape[1]), dtype=np.float32)
        out[lo : lo + m] = mean + z @ factor_arr.T
    return out.reshape(n_trials, n_channels, n_times)
