import logging

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.CoreHD._native import core_hd
from network_dismantling.greedy_reinsertion import ReinsertionCriterion, greedy_reinsertion


@dismantling_method(
    name="CoreHD",
    short_name="CoreHD",
    description=("Remove the node with the highest degree in the 2-core, computed again after each removal, until "
                 "there are no more cycles. Then break the trees that are left."),
    source="https://doi.org/10.1038/srep37954",
    includes_reinsertion=True,
)
@dismantler_wrapper
def CoreHD(network: Graph,
           stop_condition: int,
           logger: logging.Logger = logging.getLogger("dummy"),
           **kwargs) -> np.ndarray:
    """CoreHD, with the reinsertion of its authors.

    The algorithm is in ``native/core_hd.cpp``. It gives the same removals as the original code, in
    ``original/``, except when that one makes a mistake in the size of the components.

    Args:
        network: The network.
        stop_condition: Target size of the LCC.
        logger: Logger instance.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.
    """
    graph = to_core_graph(network)
    removed = core_hd(graph, stop_condition)
    removed.sort()  # The program of the authors gives the nodes by index, not in order of deletion
    # Unlike in the reinsertion methods, components can be as large as the target
    reinserted = greedy_reinsertion(graph, removed, stop_condition, ReinsertionCriterion.SMALLEST_COMPONENT)
    logger.debug(f"CoreHD chose {len(removed)} nodes and put {len(reinserted)} back")

    return removal_scores(network, removed, reinserted, order="original")
