"""Evaluation metrics for signal fidelity, EEG-to-image retrieval, and reconstruction."""

from decaf.evaluation.fidelity import (
    BANDS,
    compute_band_power,
    compute_ts_fid,
    compute_ts_fid_features,
    compute_ts_fid_split_half,
    frechet_distance,
    overall_correlation,
)
from decaf.evaluation.reconstruction import (
    evaluate_reconstructions,
    predict_and_standardize,
    reconstruct_images,
)
from decaf.evaluation.retrieval import (
    AVERAGING_LEVELS,
    PredictionCollector,
    Predictions,
    batch_topk_accuracy,
    collect_predictions,
    retrieval_scores,
    wilcoxon_paired_test,
)

__all__ = [
    "AVERAGING_LEVELS",
    "BANDS",
    "PredictionCollector",
    "Predictions",
    "batch_topk_accuracy",
    "collect_predictions",
    "compute_band_power",
    "compute_ts_fid",
    "compute_ts_fid_features",
    "compute_ts_fid_split_half",
    "evaluate_reconstructions",
    "frechet_distance",
    "overall_correlation",
    "predict_and_standardize",
    "reconstruct_images",
    "retrieval_scores",
    "wilcoxon_paired_test",
]
