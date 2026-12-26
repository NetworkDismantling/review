"""Removal order of the nodes that survive the reinsertion.

The reinsertion selects *which* nodes stay removed. The order in which they are then
removed is a separate choice, which changes the LCC curve and therefore the AUC.
"""

from typing import Sequence

import numpy as np

# Values of the ``--SortStrategy`` option of the C++ code
SORT_ORIGINAL = 0
SORT_ASCENDING_DEGREE = 1
SORT_DESCENDING_DEGREE = 2


def restore_removal_order(priorities: np.ndarray, removals: Sequence[int]) -> np.ndarray:
    """Rank the surviving nodes in the order in which the dismantling method removed them.

    Args:
        priorities: Reinsertion output, indexed by static ID. Zero marks reinserted nodes.
        removals: Static IDs in the order chosen by the dismantling method.

    Returns:
        Priorities for the same nodes, where the first one in ``removals`` has the highest value.
    """
    # dict.fromkeys drops repeated IDs and keeps the first position
    survivors = [node for node in dict.fromkeys(removals) if priorities[node] > 0]

    ordered = np.zeros_like(priorities)
    ordered[survivors] = np.arange(len(survivors), 0, -1)

    return ordered
