"""Evaluation: golden datasets and retrieval quality metrics."""

from codeai.evaluation.dataset import (
    DatasetValidation,
    GoldenDataset,
    GoldenQuestion,
    validate_dataset,
)
from codeai.evaluation.metrics import (
    dcg_at_k,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from codeai.evaluation.runner import (
    ConfigurationReport,
    EvaluationRunner,
    QuestionResult,
    compare,
)

__all__ = [
    "ConfigurationReport",
    "DatasetValidation",
    "EvaluationRunner",
    "GoldenDataset",
    "GoldenQuestion",
    "QuestionResult",
    "compare",
    "dcg_at_k",
    "mean",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "validate_dataset",
]
