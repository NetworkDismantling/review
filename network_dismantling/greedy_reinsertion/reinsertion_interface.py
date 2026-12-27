"""Greedy reinsertion: put back the removed nodes one at a time, the best one first.

The methods only differ in how they choose the node. R1, R2 and R3 are common short names for them.
"""
import logging

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import reinsertion_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.greedy_reinsertion._native import ReinsertionCriterion, greedy_reinsertion

# If more nodes are equally good, put back the one with the lowest index, or the last one removed
TIES = ("index", "last_removed")


def _greedy_reinsertion(
        network: Graph,
        removed: np.ndarray,
        stop_condition: int,
        ties: str,
        criterion: ReinsertionCriterion,
) -> np.ndarray:
    if ties not in TIES:
        raise ValueError(f"Unknown rule for the ties '{ties}'. Choose one of: {', '.join(TIES)}")
    # The core solves the ties with the order of the sequence
    candidates = np.sort(removed) if ties == "index" else removed[::-1].copy()

    # The components created are smaller than the target, as in Braunstein et al. The dismantlers,
    # instead, also accept an LCC of exactly that size
    return greedy_reinsertion(to_core_graph(network), candidates, int(stop_condition) - 1, criterion)


@reinsertion_method(
    name="Smallest Component Reinsertion",
    short_name="R1",
    description="Put back the node that ends up in the smallest component.",
    source="https://doi.org/10.1073/pnas.1605083113",
    citation="Braunstein, A., Dall’Asta, L., Semerjian, G., Zdeborová, L.: Network dismantling. Proceedings of the "
             "National Academy of Sciences 113(44), 12368–12373 (2016). https://doi.org/10.1073/pnas.1605083113",
    parameters={"ties": TIES},
)
def smallest_component(network: Graph, removed: np.ndarray, stop_condition: int, ties: str,
                       logger: logging.Logger = logging.getLogger("dummy")) -> np.ndarray:
    return _greedy_reinsertion(network, removed, stop_condition, ties, ReinsertionCriterion.SMALLEST_COMPONENT)


@reinsertion_method(
    name="Fewest Components Reinsertion",
    short_name="R2",
    description="Put back the node that joins the fewest components.",
    source="https://doi.org/10.1038/srep30062",
    citation="Morone, F., Min, B., Bo, L., Mari, R., Makse, H.A.: Collective Influence Algorithm to find influencers "
             "via optimal percolation in massively large social media. Scientific Reports 6, 30062 (2016). "
             "https://doi.org/10.1038/srep30062",
    parameters={"ties": TIES},
)
def fewest_components(network: Graph, removed: np.ndarray, stop_condition: int, ties: str,
                      logger: logging.Logger = logging.getLogger("dummy")) -> np.ndarray:
    return _greedy_reinsertion(network, removed, stop_condition, ties, ReinsertionCriterion.FEWEST_COMPONENTS)


@reinsertion_method(
    name="Smallest LCC Reinsertion",
    short_name="R3",
    description="Put back the node that gives the smallest LCC.",
    source="https://doi.org/10.1103/PhysRevE.94.012305",
    citation="Mugisha, S., Zhou, H.-J.: Identifying optimal targets of network attack by belief propagation. "
             "Physical Review E 94, 012305 (2016). https://doi.org/10.1103/PhysRevE.94.012305",
    parameters={"ties": TIES},
)
def smallest_lcc(network: Graph, removed: np.ndarray, stop_condition: int, ties: str,
                 logger: logging.Logger = logging.getLogger("dummy")) -> np.ndarray:
    return _greedy_reinsertion(network, removed, stop_condition, ties, ReinsertionCriterion.SMALLEST_LCC)
