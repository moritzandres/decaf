"""BERG linear encoding baseline (StandardScaler -> PCA -> LinearRegression)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

PoolMode = Literal["mean", "cls", "flatten"]
DEFAULT_PCA_COMPONENTS = 250
_NDIM_2D = 2
_NDIM_3D = 3
_NDIM_4D = 4


def pool_features(tokens: np.ndarray, mode: PoolMode = "mean") -> np.ndarray:
    """Pool image features into ``(N, F)``."""
    arr = np.asarray(tokens)
    if arr.ndim == _NDIM_2D:
        return arr.astype(np.float32, copy=False)
    if arr.ndim != _NDIM_3D:
        raise ValueError(f"Expected (N, n_tokens, D) or (N, D), got {arr.shape}")
    if mode == "mean":
        return arr.mean(axis=1).astype(np.float32, copy=False)
    if mode == "cls":
        return arr[:, 0, :].astype(np.float32, copy=False)
    if mode == "flatten":
        return arr.reshape(arr.shape[0], -1).astype(np.float32, copy=False)
    raise ValueError(f"Unknown pooling mode: {mode!r}")


@dataclass
class LinearEncodingBaseline:
    """Single-repeat BERG linear encoding model."""

    n_components: int = DEFAULT_PCA_COMPONENTS
    feature_pooling: PoolMode = "mean"
    random_state: int = 0

    scaler_: StandardScaler | None = field(default=None, repr=False)
    pca_: PCA | IncrementalPCA | None = field(default=None, repr=False)
    reg_: LinearRegression | None = field(default=None, repr=False)
    n_channels_: int | None = None
    n_times_: int | None = None

    def fit(self, tokens: np.ndarray, eeg: np.ndarray) -> LinearEncodingBaseline:
        if eeg.ndim != _NDIM_3D:
            raise ValueError(f"Expected eeg (N, C, T), got {eeg.shape}")
        features = pool_features(tokens, self.feature_pooling)
        if features.shape[0] != eeg.shape[0]:
            raise ValueError(f"Sample mismatch: {features.shape[0]} vs {eeg.shape[0]}")

        n_samples, n_features = features.shape
        self.n_channels_, self.n_times_ = eeg.shape[1], eeg.shape[2]
        n_comp = int(min(self.n_components, n_samples, n_features))

        self.scaler_ = StandardScaler()
        features = self.scaler_.fit_transform(features)
        if self.feature_pooling == "flatten":
            self.pca_ = IncrementalPCA(n_components=n_comp)
        else:
            self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        reduced = self.pca_.fit_transform(features).astype(np.float32)

        y = eeg.reshape(n_samples, -1).astype(np.float32)
        self.reg_ = LinearRegression()
        self.reg_.fit(reduced, y)
        return self

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        if self.reg_ is None or self.pca_ is None or self.scaler_ is None:
            raise RuntimeError("Baseline is not fitted.")
        features = pool_features(tokens, self.feature_pooling)
        reduced = self.pca_.transform(self.scaler_.transform(features)).astype(np.float32)
        pred = self.reg_.predict(reduced)
        return pred.reshape(-1, self.n_channels_, self.n_times_).astype(np.float32)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "n_components": self.n_components,
                "feature_pooling": self.feature_pooling,
                "random_state": self.random_state,
                "scaler_": self.scaler_,
                "pca_": self.pca_,
                "reg_": self.reg_,
                "n_channels_": self.n_channels_,
                "n_times_": self.n_times_,
            },
            out,
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearEncodingBaseline:
        state = joblib.load(Path(path))
        obj = cls(
            n_components=state["n_components"],
            feature_pooling=state["feature_pooling"],
            random_state=state["random_state"],
        )
        obj.scaler_ = state["scaler_"]
        obj.pca_ = state["pca_"]
        obj.reg_ = state["reg_"]
        obj.n_channels_ = state["n_channels_"]
        obj.n_times_ = state["n_times_"]
        return obj


@dataclass
class MultiRepeatLinearBaseline:
    """Ensemble of per-repeat :class:`LinearEncodingBaseline` models."""

    n_components: int = DEFAULT_PCA_COMPONENTS
    feature_pooling: PoolMode = "mean"
    models_: list[LinearEncodingBaseline] = field(default_factory=list, repr=False)

    @property
    def n_repeats(self) -> int:
        return len(self.models_)

    def fit(self, tokens: np.ndarray, eeg_repeats: np.ndarray) -> MultiRepeatLinearBaseline:
        if eeg_repeats.ndim != _NDIM_4D:
            raise ValueError(f"Expected eeg (N, R, C, T), got {eeg_repeats.shape}")
        n_reps = eeg_repeats.shape[1]
        self.models_ = []
        for r in range(n_reps):
            model = LinearEncodingBaseline(
                n_components=self.n_components,
                feature_pooling=self.feature_pooling,
                random_state=r * 10 + 1,
            )
            model.fit(tokens, eeg_repeats[:, r])
            self.models_.append(model)
            log.info("Fitted BERG repeat %d/%d", r + 1, n_reps)
        return self

    def predict_all(self, tokens: np.ndarray) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("Ensemble is not fitted.")
        return np.stack([m.predict(tokens) for m in self.models_], axis=1)

    def predict_mean(self, tokens: np.ndarray) -> np.ndarray:
        return self.predict_all(tokens).mean(axis=1)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "n_components": self.n_components,
                "feature_pooling": self.feature_pooling,
                "models_": [
                    {
                        "n_components": m.n_components,
                        "feature_pooling": m.feature_pooling,
                        "random_state": m.random_state,
                        "scaler_": m.scaler_,
                        "pca_": m.pca_,
                        "reg_": m.reg_,
                        "n_channels_": m.n_channels_,
                        "n_times_": m.n_times_,
                    }
                    for m in self.models_
                ],
            },
            out,
        )

    @classmethod
    def load(cls, path: str | Path) -> MultiRepeatLinearBaseline:
        state = joblib.load(Path(path))
        obj = cls(
            n_components=state["n_components"],
            feature_pooling=state["feature_pooling"],
        )
        for ms in state["models_"]:
            m = LinearEncodingBaseline(
                n_components=ms["n_components"],
                feature_pooling=ms["feature_pooling"],
                random_state=ms["random_state"],
            )
            m.scaler_ = ms["scaler_"]
            m.pca_ = ms["pca_"]
            m.reg_ = ms["reg_"]
            m.n_channels_ = ms["n_channels_"]
            m.n_times_ = ms["n_times_"]
            obj.models_.append(m)
        return obj
