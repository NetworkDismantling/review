"""Access to the compiled core (sources in ``src/core``)."""
from graph_tool import Graph

try:
    from network_dismantling._core import (
        Components,
        Graph as CoreGraph,
        NodeMetric,
        ReinsertionCriterion,
        best_attacks,
        collective_influence,
        greedy_reinsertion,
        lcc_threshold_dismantler,
        rescored_removals,
        two_core_threshold_dismantler,
    )
except ImportError as e:
    raise ImportError(
        "The compiled core of the package is missing, or was built for another version of Python. "
        "Build it with `pixi run install-local`."
    ) from e

__all__ = [
    "Components",
    "CoreGraph",
    "NodeMetric",
    "ReinsertionCriterion",
    "best_attacks",
    "collective_influence",
    "greedy_reinsertion",
    "lcc_threshold_dismantler",
    "rescored_removals",
    "to_core_graph",
    "two_core_threshold_dismantler",
]


def to_core_graph(network: Graph) -> CoreGraph:
    """Convert a network. Nodes are identified by their vertex index, not by their static ID.

    Args:
        network: The network. The direction of the edges is ignored.

    Raises:
        ValueError: If some vertices are filtered out: they would count as isolated nodes.
    """
    num_nodes = network.num_vertices(ignore_filter=True)
    if network.num_vertices() != num_nodes:
        raise ValueError("Networks with filtered vertices are not supported")

    return CoreGraph(num_nodes, network.get_edges().astype("int64", order="C", copy=False))
