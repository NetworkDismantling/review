"""What follows every reinsertion: the removal order of the nodes that were not put back."""
from typing import Sequence

import numpy as np
from graph_tool import Graph

REMOVAL_ORDERS = ("degree", "original")
# Written instead of the name of a reinsertion method, to leave out the one that is part of a method
NO_REINSERTION = "none"


def removal_scores(
        network: Graph,
        removed: Sequence[int],
        reinserted: Sequence[int],
        order: str,
) -> np.ndarray:
    """Score the vertices that remain removed after a reinsertion.

    Args:
        network: The whole network.
        removed: Vertices removed by the dismantling method, in order.
        reinserted: Vertices put back.
        order: ``"original"`` keeps the order of the dismantling method, ``"degree"`` sorts by
            descending number of neighbours in the whole network. Ties are broken by index.

    Returns:
        An array with a score for each vertex: the highest is removed first, 0 is not removed.
    """
    removed = np.asarray(removed, dtype=np.int64)
    remaining = removed[~np.isin(removed, np.asarray(reinserted, dtype=np.int64))]

    if order == "degree":
        remaining = np.sort(remaining)
        remaining = remaining[np.argsort(-num_neighbors(network)[remaining], kind="stable")]
    elif order != "original":
        raise ValueError(f"Unknown order '{order}'. Choose one of: {', '.join(REMOVAL_ORDERS)}")

    scores = np.zeros(network.num_vertices(), dtype=np.int64)
    scores[remaining] = np.arange(len(remaining), 0, -1)

    return scores


def num_neighbors(network: Graph) -> np.ndarray:
    """Count the distinct neighbours: self-loops and parallel edges do not matter."""
    edges = np.sort(network.get_edges(), axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)

    return np.bincount(edges.ravel().astype(np.int64), minlength=network.num_vertices())
