"""Scores of the nodes, for the methods that compute them with floating point numbers."""
import numpy as np


def tie_scores(scores: np.ndarray, tolerance: float) -> np.ndarray:
    """Give the same score to the nodes whose scores only differ by the rounding.

    Equivalent nodes, e.g. the leaves of the same node, would otherwise have an arbitrary order.

    Args:
        scores: The score of each node.
        tolerance: Largest difference between a score and the next one, in order, that is due to the rounding.

    Returns:
        The scores, where each group of tied nodes has its lowest one.
    """
    order = np.argsort(scores, kind="stable")
    is_first = np.diff(scores[order], prepend=-np.inf) > tolerance
    tied = np.empty_like(scores)
    tied[order] = scores[order][is_first][np.cumsum(is_first) - 1]

    return tied
