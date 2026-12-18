"""Evaluation metric stubs for Precision@20 and Recall.

Note: Official competition evaluation uses the organiser's ``evaluate.py``;
these scaffold stubs are preserved for package structure compatibility.
"""

from typing import Sequence


def precision_at_k(predicted_skus: Sequence[str], actual_skus: Sequence[str], k: int = 20) -> float:
    """Calculate Precision@k for ranked phantom stock-out predictions."""
    raise NotImplementedError("Precision@k metric is not implemented yet.")


def recall_score(predicted_skus: Sequence[str], actual_skus: Sequence[str]) -> float:
    """Calculate Recall for detected phantom stock-out cases."""
    raise NotImplementedError("Recall metric is not implemented yet.")
