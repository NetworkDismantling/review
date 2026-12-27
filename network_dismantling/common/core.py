"""Access to the compiled core (sources in ``src/core``).

It does not contain any method: those written in C++ have their own module, ``_native``, in their folder.
"""
from graph_tool import Graph

try:
    from network_dismantling._core import (
        Components,
        lcc_threshold_dismantler,
        tree_breaking_order,
        two_core_threshold_dismantler,
    )
    from network_dismantling._core import Graph as CoreGraph
except ImportError as e:
    raise ImportError(
        "The compiled core of the package is missing, or was built for another version of Python. "
        "Build it with `pixi run install-local`."
    ) from e

__all__ = [
    "Components",
    "CoreGraph",
    "lcc_threshold_dismantler",
    "to_core_graph",
    "tree_breaking_order",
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
