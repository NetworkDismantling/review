"""Remove first the nodes whose neighbors have the most edges."""
import numpy as np
from graph_tool import Graph

from ndbench_example._native import neighbor_degrees
from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph


@dismantling_method(name="Neighbor Degree", short_name="ND", method_type="heuristic", citation="None: it is an example")
@dismantler_wrapper
def neighbor_degree(network: Graph, **kwargs) -> np.ndarray:
    return neighbor_degrees(to_core_graph(network))
