import sys
from logging import Logger, getLogger

from graph_tool import Graph

from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.domirank.domirank import domirank_scores
from network_dismantling.registry import Parameter

# As in Fig. S3 of the paper: 100 values, evenly spaced up to the limit. There is no solution at the limit, and the last
# value is the one used in the code of the authors
SIGMAS = [*(step / 100 for step in range(1, 100)), 0.9999]


@dismantling_method(
    name="DomiRank",
    short_name="DR",
    parameters={"sigma": Parameter(SIGMAS, minimum=sys.float_info.min, maximum=1 - sys.float_info.epsilon)},
    # The authors choose the value with the lowest AUC, on each network
    best_of=["sigma"],
    dynamic=False,
    source="https://doi.org/10.5281/zenodo.8369910",
    citation="Engsig, M., Tejedor, A., Moreno, Y. et al. DomiRank Centrality reveals structural fragility of complex networks via node dominance. Nat Commun 15, 56 (2024). https://doi.org/10.1038/s41467-023-44257-0",
)
@dismantler_wrapper
def domirank(network: Graph, sigma: float, logger: Logger = getLogger("dummy"), **kwargs):
    """Remove first the nodes with the highest DomiRank, computed once on the whole network.

    Args:
        network: The network.
        sigma: Competition between the neighbors, as a fraction of the highest one for which the scores exist.
        logger: Logger instance.
        **kwargs: Ignored.
    """
    return domirank_scores(network, sigma, logger=logger)
