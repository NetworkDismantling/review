import logging

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import Components, to_core_graph, tree_breaking_order
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.decycler._native import decycling_set
from network_dismantling.greedy_reinsertion import ReinsertionCriterion, greedy_reinsertion
from network_dismantling.registry import Parameter

SOURCE = "https://github.com/abraunst/decycler"
# The program of the authors does not choose a seed: this is the default one of rand()
AUTHORS_SEED = 1
# For the generator 0 is the same as 1
PARAMETERS = {"seed": Parameter([AUTHORS_SEED], minimum=1, maximum=2 ** 32 - 1)}


def min_sum(network: Graph, max_component_size: int, seed: int) -> np.ndarray:
    """Choose the nodes that break all the cycles, then those that break the trees left.

    The first ones come from ``native/min_sum.cpp``, that only knows the edges: it derives from code released
    under the GPLv2 only, and must stay independent of the rest. The trees are broken by the core.

    As in the program of the authors, the last node belongs to a tree that is already small enough. It is not
    needed to reach the target, but the reinsertion starts from all of them.

    Args:
        network: The network.
        max_component_size: Target size of the components.
        seed: Seed of the order in which the nodes exchange their messages.

    Returns:
        The nodes to remove, in order.

    Raises:
        RuntimeError: If the algorithm does not converge to a network without cycles.
    """
    graph = to_core_graph(network)
    edges = network.get_edges().astype("int64", order="C", copy=False)
    decycling = decycling_set(graph.num_nodes, edges, seed)

    try:
        breaking = tree_breaking_order(graph.simplified(), decycling, 1)
    except ValueError as e:
        raise RuntimeError("Min-Sum did not find a solution: there still are cycles") from e

    components = Components(graph)
    for node in decycling:
        components.remove(node)
    num_breaking = 0
    for node in breaking:
        size = components.lcc_size
        if size <= 1:
            break  # Nothing left to break: the original program gives no node either
        components.remove(node)
        num_breaking += 1
        if size <= max_component_size:
            break

    return np.concatenate([decycling, breaking[:num_breaking]])


@dismantling_method(
    name="Min-Sum",
    short_name="MS",
    description=("Find a small set of nodes that breaks all the cycles, by passing messages between neighbors. Then "
                 "break the trees that are left."),
    source=SOURCE,
    parameters=PARAMETERS,
)
@dismantler_wrapper
def MS(network: Graph, stop_condition: int, seed: int, **kwargs) -> np.ndarray:
    """Min-Sum: remove the nodes that break all the cycles, by index, then those that break the trees left.

    It gives the same removals as the original code, in ``original/``.

    Args:
        network: The network.
        stop_condition: Target size of the LCC.
        seed: Seed of the order in which the nodes exchange their messages.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.

    Raises:
        RuntimeError: If the algorithm does not converge to a network without cycles.
    """
    removed = min_sum(network, stop_condition, seed)

    return removal_scores(network, removed, reinserted=[], order="original")


@dismantling_method(
    name="Min-Sum + Reinsertion",
    short_name="MS +R",
    description=("Min-Sum, followed by the reinsertion of its authors: it starts from all the nodes that Min-Sum "
                 "chooses."),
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

    Args:
        network: The network.
        stop_condition: Target size of the LCC.
        seed: Seed of the order in which the nodes exchange their messages.
        logger: Logger instance.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.

    Raises:
        RuntimeError: If the algorithm does not converge to a network without cycles.
    """
    removed = min_sum(network, stop_condition, seed)
    removed.sort()  # The nodes left are removed by index, and the ties are solved in the same way
    # The components must be smaller than the target, as in the reinsertion methods
    reinserted = greedy_reinsertion(
        to_core_graph(network), removed, stop_condition - 1, ReinsertionCriterion.SMALLEST_COMPONENT,
    )
    logger.debug(f"Min-Sum chose {len(removed)} nodes and put {len(reinserted)} back")

    return removal_scores(network, removed, reinserted, order="original")
