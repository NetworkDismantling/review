"""Dismantlers for the methods that score all the nodes once, before any removal.

The whole removal order is known in advance, thus the removals are computed by compiled code. See
:mod:`network_dismantling.common.dismantlers` for the methods that choose a node at a time.
"""
import logging
from time import perf_counter
from typing import Callable, Dict, Tuple

import numpy as np
from graph_tool import Graph
from graph_tool.structure import vertex_percolation

from network_dismantling.common import core
from network_dismantling.common.removal import Removal, RemovalsList

# Removed vertices, sizes of the LCC and of the SLCC after each removal
RemovalArrays = Tuple[np.ndarray, np.ndarray, np.ndarray]


def threshold_dismantler(
        network: Graph,
        predictor: Callable,
        generator_args: Dict,
        stop_condition: int,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs,
) -> Tuple[RemovalsList, float, float]:
    """Remove the nodes by descending score, wherever they are.

    Args:
        network: The network. It is not modified.
        predictor: Called with the network and ``generator_args``. Returns the scores, by vertex
            index, and the time spent. Ties are broken by vertex index.
        generator_args: Arguments of the predictor.
        stop_condition: Stop when the LCC is not larger than this number of nodes.
        logger: Logger instance.
        **kwargs: Ignored.

    Returns:
        The removals (at least one), the prediction time and the dismantling time in seconds.
        Removed nodes do not count as components.
    """
    return _dismantle(network, predictor, generator_args, stop_condition, _remove_all, logger)


def lcc_threshold_dismantler(
        network: Graph,
        predictor: Callable,
        generator_args: Dict,
        stop_condition: int,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs,
) -> Tuple[RemovalsList, float, float]:
    """Remove the nodes by descending score, skipping those outside the LCC.

    A skipped node may be removed later, if its component becomes the largest one. If several
    components are the largest, the node with the highest score among them is removed.

    See :func:`threshold_dismantler` for the arguments and the returned values.
    """
    return _dismantle(network, predictor, generator_args, stop_condition, _remove_from_lcc, logger)


def two_core_threshold_dismantler(
        network: Graph,
        predictor: Callable,
        generator_args: Dict,
        stop_condition: int,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs,
) -> Tuple[RemovalsList, float, float]:
    """Remove the cycles by descending score, then break the trees that are left.

    The node removed is the one with the highest score in the largest component of the 2-core. When
    the 2-core is empty the scores no longer matter: the largest tree is broken at the node that
    leaves the smallest components, as in Braunstein et al. (https://doi.org/10.1073/pnas.1605083113).
    If several components are the largest, the one with the lowest vertex index is chosen.

    The scores of the nodes outside the initial 2-core are never used. See
    :func:`threshold_dismantler` for the arguments and the returned values.
    """
    return _dismantle(network, predictor, generator_args, stop_condition, _remove_from_two_core, logger)


def _dismantle(
        network: Graph,
        predictor: Callable,
        generator_args: Dict,
        stop_condition: int,
        dismantler: Callable[[Graph, np.ndarray, int], RemovalArrays],
        logger: logging.Logger,
) -> Tuple[RemovalsList, float, float]:
    predictions, prediction_time = predictor(network, **generator_args)
    predictions = np.asarray(predictions)
    if len(predictions) != network.num_vertices():
        raise ValueError(f"Got {len(predictions)} scores for {network.num_vertices()} nodes")

    order = np.argsort(-predictions, kind="stable")

    start_time = perf_counter()
    vertices, lcc_sizes, slcc_sizes = dismantler(network, order, int(stop_condition))
    dismantle_time = perf_counter() - start_time

    logger.debug(f"Removed {len(vertices)} nodes in {dismantle_time}s")

    static_id = network.vertex_properties["static_id"].a
    removals = [
        Removal(*removal) for removal in zip(
            range(1, len(vertices) + 1),
            static_id[vertices].tolist(),
            predictions[vertices].astype(float).tolist(),
            lcc_sizes.tolist(),
            slcc_sizes.tolist(),
        )
    ]

    return removals, prediction_time, dismantle_time


def component_sizes(network: Graph, order: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the sizes of the LCC and of the SLCC after each removal, until nothing is left.

    Args:
        network: The network.
        order: All the vertices, in order of removal.
    """
    # Nodes are added back from the last one: the size before a removal is the one after the
    # removal that precedes it, and nothing is left after the last
    vertices = order[::-1]
    lcc_sizes, _ = vertex_percolation(network, vertices)
    slcc_sizes, _ = vertex_percolation(network, vertices, second=True)

    return tuple(np.append(sizes[-2::-1], 0).astype(np.int64) for sizes in (lcc_sizes, slcc_sizes))


def _remove_all(network: Graph, order: np.ndarray, stop_condition: int) -> RemovalArrays:
    lcc_sizes, slcc_sizes = component_sizes(network, order)
    num_removals = np.argmax(lcc_sizes <= stop_condition) + 1

    return order[:num_removals], lcc_sizes[:num_removals], slcc_sizes[:num_removals]


def _remove_from_lcc(network: Graph, order: np.ndarray, stop_condition: int) -> RemovalArrays:
    return core.lcc_threshold_dismantler(core.to_core_graph(network), order, stop_condition)


def _remove_from_two_core(network: Graph, order: np.ndarray, stop_condition: int) -> RemovalArrays:
    return core.two_core_threshold_dismantler(core.to_core_graph(network), order, stop_condition)
