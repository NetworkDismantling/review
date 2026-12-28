"""The fewest nodes that dismantle a small network, to know how far the other methods are from the optimum."""
import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.exact_search._native import MAX_NODES
from network_dismantling.exact_search._native import exact_search as search
from network_dismantling.registry import Parameter


@dismantling_method(
    name="Exact search",
    short_name="Optimal",
    method_type="optimization",
    description="Remove the fewest nodes that reach the target. It takes a time that grows exponentially with their "
                "number: it is feasible with up to 15 or 20 removals. Only their number is optimal, not the area under "
                "the curve.",
    parameters={"max_steps": Parameter([20_000_000], minimum=1)},
    max_nodes=MAX_NODES,
)
@dismantler_wrapper
def exact_search(network: Graph, stop_condition: int, max_steps: int, **kwargs) -> np.ndarray:
    """Exact search. See ``native/exact_search.hpp``.

    Args:
        network: The network.
        stop_condition: Target size of the LCC.
        max_steps: Size of the search tree after which the search is given up.

    Raises:
        RuntimeError: If the search is given up. The message says how many removals are needed at least.
    """
    removals_num, complete, removed = search(to_core_graph(network), stop_condition, max_steps)
    if not complete:
        raise RuntimeError(f"at least {removals_num} removals are needed, but the optimum was not found in "
                           f"{max_steps} steps")

    return removal_scores(network, removed, reinserted=[], order="original")
