import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.EI._native import explosive_immunization
from network_dismantling.registry import Parameter, Variant

# The authors use the current time: every run is different. This is the default one of std::mt19937, as in GND
DEFAULT_SEED = 5489


@dismantling_method(
    name="Explosive Immunization",
    short_name="EI",
    source="https://github.com/pclus/explosive-immunization/",
    parameters={
        "sigma": Parameter([1, 2], choices=[1, 2]),
        "candidates": Parameter([1000], minimum=1),
        "seed": Parameter([DEFAULT_SEED], minimum=0, maximum=2 ** 32 - 1),
    },
    variants=[
        Variant(
            f"EI_s{sigma}",
            parameters={"sigma": sigma, "candidates": 1000, "seed": DEFAULT_SEED},
            name=rf"Explosive Immunization $\sigma={sigma}$",
            short_name=rf"EI $\sigma={sigma}$",
        )
        for sigma in (1, 2)
    ],
)
@dismantler_wrapper
def ExplosiveImmunization(network: Graph, sigma: int, candidates: int, seed: int, stop_condition: int,
                          **kwargs) -> np.ndarray:
    """Explosive Immunization.

    The algorithm is in ``native/explosive_immunization.cpp``. It gives the same removals as the original
    code, in ``original/``.

    All the nodes start as removed, and are put back one at a time: the opposite is the order of removal.
    Up to the target size of the LCC they are chosen with sigma 1, and from there on with ``sigma``. Hence
    the two values remove the same nodes, in a different order.

    Args:
        network: The network.
        sigma: Score of the nodes, 1 or 2.
        candidates: How many random nodes are compared, each time that one is put back.
        seed: Seed of the choice of the candidates.
        stop_condition: Target size of the LCC.

    Returns:
        The scores of the vertices: the highest is removed first.
    """
    removed = explosive_immunization(
        to_core_graph(network), switch_size=stop_condition, sigma=sigma, candidates=candidates, seed=seed,
    )

    return removal_scores(network, removed, reinserted=[], order="original")
