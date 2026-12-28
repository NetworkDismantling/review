import logging
import sys

from graph_tool import Graph

from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.multiscale_entanglement.entanglement_functions import (
    beta_large,
    beta_mid,
    beta_small,
    entanglement,
)
from network_dismantling.registry import Parameter, Variant


def _scale_variants(scale: str, symbol: str, beta: float, plot_color: str) -> list[Variant]:
    """Name one of the values of beta, with and without the reinsertion."""
    name = f"{scale.capitalize()}-scale Network Entanglement"
    short_name = rf"$\mathrm{{NE}}_{symbol}$"

    return [
        Variant(
            f"network_entanglement_{scale}",
            parameters={"beta": beta},
            name=name,
            short_name=short_name,
            plot_color=plot_color,
        ),
        Variant(
            f"network_entanglement_{scale}_reinsertion",
            parameters={"beta": beta},
            reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
            name=f"{name} + Reinsertion",
            short_name=f"{short_name} +R",
            plot_color=plot_color,
        ),
    ]


@dismantling_method(
    name="Network Entanglement",
    short_name="NE",
    # Its logarithm is used: 0 is not valid
    parameters={"beta": Parameter([beta_small, beta_mid, beta_large], minimum=sys.float_info.min, maximum=1)},
    variants=[
        *_scale_variants("small", "s", beta_small, "#ebae07"),
        *_scale_variants("mid", "m", beta_mid, "#34e8eb"),
        *_scale_variants("large", "l", beta_large, "#ed02e9"),
    ],
    citation="Ghavasieh, A., Stella, M., Biamonte, J. et al. Unraveling the effects of multiscale network entanglement on empirical systems. Commun Phys 4, 129 (2021). https://doi.org/10.1038/s42005-021-00633-0",
)
@dismantler_wrapper
def network_entanglement(network: Graph,
                         beta: float,
                         num_threads: int = 1,
                         logger: logging.Logger = logging.getLogger("dummy"),
                         **kwargs):
    return entanglement(network, beta, num_threads=num_threads, logger=logger)
