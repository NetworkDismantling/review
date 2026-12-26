"""Metrics of a dismantling, computed from its removals."""
from operator import attrgetter
from typing import Dict, Union

from scipy.integrate import simpson

from network_dismantling.common.removal import RemovalsList


def evaluate_removals(removals: RemovalsList) -> Dict[str, Union[int, float]]:
    """Compute the metrics of a sequence of removals.

    Sizes are absolute node counts, and so is the area under the curve: divide it by the number
    of nodes to compare different networks.

    Args:
        removals: The removals, in order. At least one.

    Returns:
        ``rem_num`` (number of removals), ``r_auc`` (area under the curve of the LCC size,
        Simpson's rule), and the removal at which the SLCC is the largest: its number
        (``slcc_peak_at``) and the sizes after it (``lcc_size_at_peak``, ``slcc_size_at_peak``).
        The first one is chosen if there are several.

    Raises:
        ValueError: If there are no removals.
    """
    if len(removals) == 0:
        raise ValueError("Cannot evaluate a dismantling without removals")

    peak = max(removals, key=attrgetter("slcc_size"))

    return {
        "rem_num": len(removals),
        "r_auc": float(simpson([r.lcc_size for r in removals], dx=1)),
        "slcc_peak_at": peak.removal_num,
        "lcc_size_at_peak": peak.lcc_size,
        "slcc_size_at_peak": peak.slcc_size,
    }
