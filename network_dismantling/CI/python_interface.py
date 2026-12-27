import logging

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.CI._native import collective_influence
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.registry import Parameter, Variant


@dismantling_method(
    name="Collective Influence",
    short_name="CI",
    source="https://github.com/makselab/Collective-Influence",
    includes_reinsertion=True,
    parameters={"l": Parameter([1, 2, 3], minimum=0)},
    variants=[
        Variant(
            f"CollectiveInfluenceL{l}",
            parameters={"l": l},
            name=rf"Collective Influence $\ell-{l}$",
            short_name=rf"CI $\ell-{l}$",
            plot_color=plot_color,
        )
        for l, plot_color in [(1, "#eb6434"), (2, "#d62728"), (3, "#eb3434")]
    ],
)
@dismantler_wrapper
def CollectiveInfluence(network: Graph,
                        l: int,
                        stop_condition: int,
                        logger: logging.Logger = logging.getLogger("dummy"),
                        **kwargs) -> np.ndarray:
    """Collective Influence, with the reinsertion of its authors.

    The algorithm is in ``native/collective_influence.cpp``. It gives the same removals as the
    original code, in ``original/``.

    Args:
        network: The network.
        l: Radius of the ball around each node.
        stop_condition: Target size of the LCC.
        logger: Logger instance.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.
    """
    removed = collective_influence(to_core_graph(network), l, stop_condition)
    logger.debug(f"Collective Influence chose {len(removed)} nodes")

    return removal_scores(network, removed, reinserted=[], order="original")
