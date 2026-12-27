"""Explosive Immunization, compared with the output of the original C code (exploimmun.c)."""
import hashlib
import logging
from math import isqrt

import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.collection import data as collection
from graph_tool.structure import vertex_percolation

from network_dismantling.common.core import CoreGraph, to_core_graph
from network_dismantling.common.removal import removal_node_ids
from network_dismantling.EI._native import explosive_immunization
from network_dismantling.EI.python_interface import DEFAULT_SEED, ExplosiveImmunization

NUM_NODES = 200
STOP_CONDITION = 20


@pytest.fixture
def network() -> Graph:
    """A random network whose node IDs say nothing about the importance of the nodes."""
    rng = np.random.default_rng(0)

    network = Graph(directed=False)
    network.add_vertex(NUM_NODES)
    network.add_edge_list(rng.integers(0, NUM_NODES, size=(500, 2)))
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=np.arange(NUM_NODES))

    return network


def make_large_network() -> CoreGraph:
    nodes = np.arange(3000)

    return CoreGraph(3000, np.concatenate([
        # With loops and parallel edges
        np.stack([nodes, (nodes * nodes * 7 + nodes // 3) % 3000], axis=1),
        np.stack([nodes, (nodes * 37 + 11) % 3000], axis=1),
    ]))


def dismantle(network: Graph, stop_condition: int = STOP_CONDITION, **parameters) -> list[int]:
    run = ExplosiveImmunization(network=network.copy(), stop_condition=stop_condition,
                                generator_args={"stop_condition": stop_condition, **parameters},
                                logger=logging.getLogger(__name__))

    return removal_node_ids(run["removals"])


# The ends of these orders are the same for both scores: sigma 1 is always the first
@pytest.mark.parametrize("sigma, first", {1: [33, 0, 32, 2, 1], 2: [33, 32, 0, 1, 2]}.items())
@pytest.mark.parametrize("candidates, seed, others", [
    (5, 0, [25, 6, 23, 5, 24, 3, 13, 18, 31, 29, 4, 28, 27, 16, 10,
            12, 30, 7, 19, 8, 21, 15, 26, 22, 11, 17, 9, 14, 20]),
    (5, 1, [23, 6, 24, 5, 3, 31, 25, 28, 10, 13, 29, 12, 16, 19, 7,
            15, 21, 26, 20, 9, 30, 27, 14, 22, 17, 18, 11, 8, 4]),
    # More candidates than nodes: the seed does not matter
    *((1000, seed, [23, 6, 31, 25, 5, 24, 3, 29, 27, 16, 10, 4, 30, 28, 26,
                    13, 12, 8, 7, 22, 21, 20, 19, 18, 17, 15, 14, 11, 9]) for seed in (0, 1)),
])
def test_same_order_as_the_original_code(sigma, first, candidates, seed, others):
    order = explosive_immunization(to_core_graph(collection["karate"]), 4, sigma, candidates, seed)

    assert order.tolist() == [*first, *others]


@pytest.mark.parametrize("sigma, first", {1: [33, 0, 32, 2, 1, 23, 6], 2: [33, 32, 0, 1, 2, 6, 23]}.items())
def test_the_highest_random_number_is_skipped(sigma, first):
    # With this seed it is the 41st: it would give node 34, that does not exist
    order = explosive_immunization(to_core_graph(collection["karate"]), 4, sigma, candidates=5, seed=74800405)

    assert order.tolist() == [*first, 24, 25, 27, 5, 31, 3, 29, 16, 10, 13, 28, 22, 19, 9, 4, 17, 8, 26, 30, 7, 21, 20,
                              15, 12, 14, 18, 11]


@pytest.mark.parametrize("sigma, switch_size, digest", [
    (1, 30, "f03706cab0fb21776ff4703ea3d24200a30803cb46232f77298a94890b8f8c36"),
    (1, 300, "f03706cab0fb21776ff4703ea3d24200a30803cb46232f77298a94890b8f8c36"),
    (2, 30, "43b5ce40b61dc2ff30bfd9671b8bb0d63557d83ae64b8ccff488742886237c09"),
    (2, 300, "3af495ae32e20c9acffbd4c8fdecf284d1ac44966c9e7e956f1ab0365176d75c"),
])
def test_same_order_in_a_large_network(sigma, switch_size, digest):
    order = explosive_immunization(make_large_network(), switch_size, sigma, candidates=100, seed=5489)

    assert hashlib.sha256(order.astype("<i8").tobytes()).hexdigest() == digest


def test_the_second_score_starts_at_the_square_root_of_the_number_of_nodes(network):
    order = explosive_immunization(to_core_graph(network), isqrt(NUM_NODES), sigma=2, candidates=10, seed=DEFAULT_SEED)

    # The nodes outside the LCC are also removed: the run is the beginning of the order, whatever the target
    for stop_condition in (STOP_CONDITION, 2 * STOP_CONDITION):
        removed = dismantle(network, stop_condition, sigma=2, candidates=10, seed=DEFAULT_SEED)
        assert removed == order[:len(removed)].tolist()


def test_the_target_is_reached_by_the_last_removal(network):
    removed = dismantle(network, sigma=1, candidates=NUM_NODES, seed=DEFAULT_SEED)
    others = np.setdiff1d(np.arange(NUM_NODES), removed)
    # Sizes of the LCC after adding 1, 2, ... nodes
    sizes, _ = vertex_percolation(network, np.concatenate([others, removed[::-1]]))

    assert sizes[len(others) - 1] <= STOP_CONDITION < sizes[len(others)]


def test_the_seed_decides_the_order(network):
    orders = [dismantle(network, sigma=1, candidates=10, seed=seed) for seed in (0, 0, 1)]

    assert orders[0] == orders[1] != orders[2]


def test_limits():
    # The components never reach the size at which the score changes
    pairs = CoreGraph(4, np.array([[0, 1], [2, 3]]))
    assert sorted(explosive_immunization(pairs, 2, sigma=2, candidates=2, seed=0)) == [0, 1, 2, 3]
    assert explosive_immunization(CoreGraph(1, np.empty((0, 2), dtype=int)), 0, 1, 1, 0).tolist() == [0]
    assert explosive_immunization(CoreGraph(0, np.empty((0, 2), dtype=int)), 0, 1, 1, 0).tolist() == []
    with pytest.raises(ValueError, match="at least one candidate"):
        explosive_immunization(pairs, 1, sigma=1, candidates=0, seed=0)
    with pytest.raises(ValueError, match="sigma must be 1 or 2"):
        explosive_immunization(pairs, 1, sigma=3, candidates=1, seed=0)
