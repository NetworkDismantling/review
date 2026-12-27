import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.GND._native import gnd
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Variant


@dismantling_method(
    name="Generalized Network Dismantling",
    short_name="GND",
    plot_color="#ffbb78",
    source="https://github.com/renxiaolong/Generalized-Network-Dismantling",
    variants=[
        Variant(
            "GNDR",
            # The authors remove the nodes left after the reinsertion by descending degree
            reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
            plot_color="#ff7f0e",
        ),
    ],
)
@dismantler_wrapper
def GND(network: Graph, stop_condition: int, **kwargs) -> np.ndarray:
    """Generalized Network Dismantling, with unit costs.

    The algorithm is in ``native/gnd.cpp``. It gives the same removals as the original code, in
    ``original/``.

    Args:
        network: The network.
        stop_condition: Target size of the LCC.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.

    Raises:
        RuntimeError: If the largest component cannot be split.
    """
    removed = gnd(to_core_graph(network), stop_condition)

    return removal_scores(network, removed, reinserted=[], order="original")
