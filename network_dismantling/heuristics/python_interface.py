#   This file is part of the Network Dismantling review,
#   proposed in the paper "Robustness and resilience of complex networks"
#   by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson,
#   Hernán A. Makse, Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.
#
#   This is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   The project is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with the code.  If not, see <http://www.gnu.org/licenses/>.

"""Auto-register node-metric heuristics as dismantling methods.

Each scoring function from :mod:`~network_dismantling.heuristics.sorters` is
wrapped with :func:`~network_dismantling.common.dismantlers.dismantler_wrapper`
and registered via :func:`~network_dismantling._sorters.dismantling_method` so
that they are automatically available on the command line.

The scores are computed once, on the whole network, or again after each removal: these methods have
the suffix ``_dynamic``, and are implemented in ``native/rescoring.cpp``.
"""

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.heuristics._native import NodeMetric, rescored_removals
from network_dismantling.heuristics.sorters import (
    get_betweenness_centrality,
    get_degree,
    get_eigenvector_centrality,
    get_pagerank,
    get_random,
)
from network_dismantling.registry import Parameter

_ATTACKS_AND_FAILURES = (
    "Albert, R., Jeong, H., Barabási, A.-L.: Error and attack tolerance of complex networks. "
    "Nature 406, 378–382 (2000). https://doi.org/10.1038/35019019"
)
_BETWEENNESS = (
    "Freeman, L.C.: A set of measures of centrality based on betweenness. "
    "Sociometry 40(1), 35–41 (1977). https://doi.org/10.2307/3033543"
)
_EIGENVECTOR = (
    "Bonacich, P.: Factoring and weighting approaches to status scores and clique identification. "
    "The Journal of Mathematical Sociology 2(1), 113–120 (1972). https://doi.org/10.1080/0022250X.1972.9989806"
)
_PAGERANK = (
    "Brin, S., Page, L.: The anatomy of a large-scale hypertextual Web search engine. "
    "Computer Networks and ISDN Systems 30(1–7), 107–117 (1998). https://doi.org/10.1016/S0169-7552(98)00110-X"
)
_SCORED_AGAIN = (
    "Holme, P., Kim, B.J., Yoon, C.N., Han, S.K.: Attack vulnerability of complex networks. "
    "Physical Review E 65, 056109 (2002). https://doi.org/10.1103/PhysRevE.65.056109"
)

# ---------------------------------------------------------------------------
# Static heuristics (scored once, then removed by decreasing score)
# ---------------------------------------------------------------------------

@dismantling_method(
    name="Degree",
    short_name="Degree",
    method_type="heuristic",
    description="Remove nodes by decreasing normalised degree.",
    citation=_ATTACKS_AND_FAILURES,
)
@dismantler_wrapper
def degree(network: Graph, **kwargs):
    return get_degree(network)


@dismantling_method(
    name="Eigenvector Centrality",
    short_name="EigC",
    method_type="heuristic",
    description="Remove nodes by decreasing eigenvector centrality.",
    citation=_EIGENVECTOR,
)
@dismantler_wrapper
def eigenvector_centrality(network: Graph, **kwargs):
    return get_eigenvector_centrality(network)


@dismantling_method(
    name="PageRank",
    short_name="PR",
    method_type="heuristic",
    description="Remove nodes by decreasing PageRank score.",
    citation=_PAGERANK,
)
@dismantler_wrapper
def pagerank(network: Graph, **kwargs):
    return get_pagerank(network)


@dismantling_method(
    name="Betweenness Centrality",
    short_name="BC",
    method_type="heuristic",
    description="Remove nodes by decreasing betweenness centrality.",
    citation=_BETWEENNESS,
)
@dismantler_wrapper
def betweenness_centrality(network: Graph, **kwargs):
    return get_betweenness_centrality(network)


@dismantling_method(
    name="Random",
    short_name="Rnd",
    method_type="heuristic",
    description="Remove nodes in random order (baseline).",
    citation=_ATTACKS_AND_FAILURES,
    parameters={"seed": Parameter([0], minimum=0)},
)
@dismantler_wrapper
def random(network: Graph, seed: int, **kwargs):
    """Remove the nodes in random order.

    Args:
        network: The network.
        seed: Seed of the random order.

    Returns:
        The scores of the vertices: the highest is removed first.
    """
    return get_random(network, seed)


# ---------------------------------------------------------------------------
# Dynamic heuristics (scored again after each removal)
# ---------------------------------------------------------------------------

def _rescored(network: Graph, metric: NodeMetric, stop_condition: int, num_threads: int) -> np.ndarray:
    """Remove the node with the highest score, compute the scores again, and so on.

    Args:
        network: The network.
        metric: How the nodes are scored.
        stop_condition: Target size of the LCC.
        num_threads: Threads that compute the scores. The result does not depend on it.

    Returns:
        The position of each vertex in the order of removal, from the highest. 0 is not removed.
    """
    removed = rescored_removals(to_core_graph(network), metric, stop_condition, num_threads=num_threads)

    return removal_scores(network, removed, reinserted=[], order="original")


@dismantling_method(
    name="Degree (dynamic)",
    short_name="Degree (dynamic)",
    method_type="heuristic",
    description="Remove the node with the highest degree, computed again after each removal.",
    citation=_SCORED_AGAIN,
    dynamic=True,
)
@dismantler_wrapper
def degree_dynamic(network: Graph, stop_condition: int, num_threads: int = 1, **kwargs):
    return _rescored(network, NodeMetric.DEGREE, stop_condition, num_threads)


@dismantling_method(
    name="Eigenvector Centrality (dynamic)",
    short_name="EigC (dynamic)",
    method_type="heuristic",
    description="Remove the node with the highest eigenvector centrality, computed again after each removal.",
    citation=f"{_EIGENVECTOR}\n{_SCORED_AGAIN}",
    dynamic=True,
)
@dismantler_wrapper
def eigenvector_centrality_dynamic(network: Graph, stop_condition: int, num_threads: int = 1, **kwargs):
    return _rescored(network, NodeMetric.EIGENVECTOR, stop_condition, num_threads)


@dismantling_method(
    name="PageRank (dynamic)",
    short_name="PR (dynamic)",
    method_type="heuristic",
    description="Remove the node with the highest PageRank score, computed again after each removal.",
    citation=f"{_PAGERANK}\n{_SCORED_AGAIN}",
    dynamic=True,
)
@dismantler_wrapper
def pagerank_dynamic(network: Graph, stop_condition: int, num_threads: int = 1, **kwargs):
    return _rescored(network, NodeMetric.PAGERANK, stop_condition, num_threads)


@dismantling_method(
    name="Betweenness Centrality (dynamic)",
    short_name="BC (dynamic)",
    method_type="heuristic",
    description="Remove the node with the highest betweenness centrality, computed again after each removal.",
    citation=f"{_BETWEENNESS}\n{_SCORED_AGAIN}",
    dynamic=True,
)
@dismantler_wrapper
def betweenness_centrality_dynamic(network: Graph, stop_condition: int, num_threads: int = 1, **kwargs):
    return _rescored(network, NodeMetric.BETWEENNESS, stop_condition, num_threads)
