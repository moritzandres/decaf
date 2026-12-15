"""Baseline EEG encoding/generation models (BERG, Concept2Brain, JET, residual noise)."""

from decaf.models.baselines.berg import (
    LinearEncodingBaseline,
    MultiRepeatLinearBaseline,
)
from decaf.models.baselines.concept2brain import (
    Concept2BrainModule,
    ConditionalVAE,
    LatentNN,
)
from decaf.models.baselines.jet import JetBackbone, JetModule
from decaf.models.baselines.residual_noise import (
    fit_residual_covariance,
    load_noise_model,
    sample_residual_noise,
)

__all__ = [
    "Concept2BrainModule",
    "ConditionalVAE",
    "JetBackbone",
    "JetModule",
    "LatentNN",
    "LinearEncodingBaseline",
    "MultiRepeatLinearBaseline",
    "fit_residual_covariance",
    "load_noise_model",
    "sample_residual_noise",
]
