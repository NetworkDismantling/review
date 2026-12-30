import logging
import sys

from graph_tool import Graph

from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.multiscale_entanglement.entanglement import (
    beta_large,
    beta_mid,
    beta_small,
    entanglement,
)
from network_dismantling.registry import Parameter, Variant


def _scale_variants(scale: str, symbol: str, beta: float) -> list[Variant]:
    """Name one of the values of beta, with and without the reinsertion."""
    name = f"{scale.capitalize()}-scale Network Entanglement"
    short_name = rf"$\mathrm{{NE}}_{symbol}$"

    return [
        Variant(
            f"network_entanglement_{scale}",
            parameters={"beta": beta},
            name=name,
            short_name=short_name,
        ),
        Variant(
            f"network_entanglement_{scale}_reinsertion",
            parameters={"beta": beta},
            reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
            name=f"{name} + Reinsertion",
            short_name=f"{short_name} +R",
        ),
    ]


@dismantling_method(
    name="Network Entanglement",
    short_name="NE",
    description=("Remove first the nodes with the highest entanglement, computed once: how much the spectral entropy "
                 "of the network changes if the node is detached."),
    # Its logarithm is used: 0 is not valid
    parameters={"beta": Parameter([beta_small, beta_mid, beta_large], minimum=sys.float_info.min, maximum=1)},
    variants=[
        *_scale_variants("small", "s", beta_small),
        *_scale_variants("mid", "m", beta_mid),
        *_scale_variants("large", "l", beta_large),
    ],
    citation="Ghavasieh, A., Stella, M., Biamonte, J. et al. Unraveling the effects of multiscale network entanglement on empirical systems. Commun Phys 4, 129 (2021). https://doi.org/10.1038/s42005-021-00633-0",
)
@dismantler_wrapper
def network_entanglement(network: Graph,
                         beta: float,
                         num_threads: int = 1,
                         logger: logging.Logger = logging.getLogger("dummy"),
                         **kwargs):
    """Remove first the nodes with the highest entanglement, computed once on the whole network.

    Args:
        network: The network.
        beta: Fraction that sets the time scale: it is left of the slowest exponential.
        num_threads: Threads to use. The result does not depend on it.
        logger: Logger instance.

    Returns:
        The scores of the vertices: the highest is removed first.
    """
    return entanglement(network, beta, num_threads=num_threads, logger=logger)
