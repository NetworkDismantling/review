import logging

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.decycler._native import min_sum
from network_dismantling.greedy_reinsertion import ReinsertionCriterion, greedy_reinsertion
from network_dismantling.registry import Parameter

SOURCE = "https://github.com/abraunst/decycler"
# The program of the authors does not choose a seed: this is the default one of rand()
AUTHORS_SEED = 1
# For the generator 0 is the same as 1
PARAMETERS = {"seed": Parameter([AUTHORS_SEED], minimum=1, maximum=2 ** 32 - 1)}


@dismantling_method(
    name="Min-Sum",
    short_name="MS",
    plot_color="#98df8a",
    source=SOURCE,
    parameters=PARAMETERS,
)
@dismantler_wrapper
def MS(network: Graph, stop_condition: int, seed: int, **kwargs) -> np.ndarray:
    """Min-Sum: remove the nodes that break all the cycles, by index, then those that break the trees left.

    The algorithm is in ``native/min_sum.cpp``. It gives the same removals as the original code, in
    ``original/``.

    Args:
        network: The network.
        stop_condition: Target size of the LCC.
        seed: Seed of the order in which the nodes exchange their messages.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.

    Raises:
        RuntimeError: If the algorithm does not converge to a network without cycles.
    """
    removed = min_sum(to_core_graph(network), stop_condition, seed)

    return removal_scores(network, removed, reinserted=[], order="original")


@dismantling_method(
    name="Min-Sum + Reinsertion",
    short_name="MS +R",
    plot_color="#2ca02c",
    source=SOURCE,
    parameters=PARAMETERS,
    includes_reinsertion=True,
)
@dismantler_wrapper
def MSR(network: Graph,
        stop_condition: int,
        seed: int,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs) -> np.ndarray:
    """Min-Sum, with the reinsertion of its authors.

    The reinsertion starts from all the nodes that Min-Sum chooses. A run of `MS` ends when the target is
    reached, often before breaking all the cycles: ``MS+smallest_component`` starts from fewer nodes, and is
    another method, that usually removes more nodes.

    See `MS` for the arguments and the errors.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.
    """
    graph = to_core_graph(network)
    removed = min_sum(graph, stop_condition, seed)
    removed.sort()  # The nodes left are removed by index, and the ties are solved in the same way
    # The components must be smaller than the target, as in the reinsertion methods
    reinserted = greedy_reinsertion(graph, removed, stop_condition - 1, ReinsertionCriterion.SMALLEST_COMPONENT)
    logger.debug(f"Min-Sum chose {len(removed)} nodes and put {len(reinserted)} back")

    return removal_scores(network, removed, reinserted, order="original")
