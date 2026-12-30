import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.GND._native import gnd
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Parameter, Variant

# The authors do not choose a seed: this is the default one of std::mt19937
AUTHORS_SEED = 5489


@dismantling_method(
    name="Generalized Network Dismantling",
    short_name="GND",
    description=("Split the largest component in two with an approximate spectral method, remove the nodes that "
                 "connect the two parts, and repeat."),
    source="https://github.com/renxiaolong/Generalized-Network-Dismantling",
    parameters={"seed": Parameter([AUTHORS_SEED], minimum=0, maximum=2 ** 32 - 1)},
    variants=[
        Variant(
            "GNDR",
            parameters={"seed": AUTHORS_SEED},
            # The authors remove the nodes left after the reinsertion by descending degree
            reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
        ),
    ],
)
@dismantler_wrapper
def GND(network: Graph, seed: int, stop_condition: int, **kwargs) -> np.ndarray:
    """Generalized Network Dismantling, with unit costs.

    The algorithm is in ``native/gnd.cpp``. It gives the same removals as the original code, in
    ``original/``.

    Args:
        network: The network.
        seed: Seed of the random vector from which the computation of the eigenvector starts.
        stop_condition: Target size of the LCC.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.

    Raises:
        RuntimeError: If the largest component cannot be split.
    """
    removed = gnd(to_core_graph(network), stop_condition, seed)

    return removal_scores(network, removed, reinserted=[], order="original")
