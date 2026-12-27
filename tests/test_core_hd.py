"""CoreHD, compared with the output of the original C++ code (TAbyTwoCoreV01.cpp)."""
import hashlib
import logging

import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.collection import data as collection

from network_dismantling.common.core import CoreGraph
from network_dismantling.common.removal import removal_node_ids
from network_dismantling.CoreHD._native import core_hd
from network_dismantling.CoreHD.python_interface import CoreHD
from network_dismantling.utils.compare_originals import random_networks

# Vertices, in order of removal (by index), for each target size of the LCC
KARATE_REMOVALS = {
    1: [0, 1, 2, 3, 4, 5, 6, 8, 23, 24, 26, 31, 32, 33],
    4: [0, 1, 2, 5, 23, 24, 32, 33],
    10: [0, 2, 32, 33],
}
# Number of removals and digest of their sequence, for the network of 3000 nodes
LARGE_NETWORK_REMOVALS = {
    30: (751, "64aaa34c9f638f7435ba42d8efdd0a28639632ffafd992270381185ca5be81f0"),
    300: (686, "906c857fbf71d4f15773ea04865da8875cbfcd0240b9c3fed9c068fa845d0542"),
}


def make_network(num_nodes: int, edges) -> Graph:
    network = Graph(directed=False)
    network.add_vertex(num_nodes)
    network.add_edge_list(edges)

    return network


def dismantle(network: Graph, stop_condition: int) -> list[tuple]:
    network = network.copy()
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)
    run = CoreHD(network=network, stop_condition=stop_condition, generator_args={"stop_condition": stop_condition},
                 logger=logging.getLogger(__name__))

    return run["removals"]


@pytest.mark.parametrize("stop_condition", KARATE_REMOVALS)
def test_same_removals_as_the_original_code(stop_condition):
    removals = dismantle(collection["karate"], stop_condition)

    assert removal_node_ids(removals) == KARATE_REMOVALS[stop_condition]


@pytest.mark.parametrize("stop_condition", LARGE_NETWORK_REMOVALS)
def test_same_removals_in_a_large_network(stop_condition):
    nodes = np.arange(3000)
    network = make_network(3000, np.concatenate([
        # With loops and parallel edges
        np.stack([nodes, (nodes * nodes * 7 + nodes // 3) % 3000], axis=1),
        np.stack([nodes, (nodes * 37 + 11) % 3000], axis=1),
    ]))
    num_removals, digest = LARGE_NETWORK_REMOVALS[stop_condition]

    removed = np.array(removal_node_ids(dismantle(network, stop_condition)))

    assert len(removed) == num_removals
    assert hashlib.sha256(removed.astype("<i8").tobytes()).hexdigest() == digest


def test_trees_are_broken_as_in_the_original_code():
    path = make_network(100, [(node, node + 1) for node in range(99)])
    binary_tree = make_network(500, [(node, (node - 1) // 2) for node in range(1, 500)])

    assert removal_node_ids(dismantle(path, 10)) == [5, 11, 17, 24, 30, 36, 42, 49, 55, 61, 67, 74, 80, 87, 93]
    assert removal_node_ids(dismantle(binary_tree, 40)) == [7, 8, 9, 10, 11, 12, 13, 29]


def test_nodes_put_back_alone_are_counted():
    # The original code only removes 0 and 3: 5 is put back next to 2, that was put back alone before
    network = make_network(6, [(0, 1), (0, 2), (0, 5), (2, 3), (2, 5), (3, 4)])

    assert removal_node_ids(dismantle(network, 1)) == [0, 3, 5]


def test_the_target_is_reached_only_at_the_last_removal():
    # Otherwise, the last nodes could have been put back
    for name, network in random_networks(50, seed=1):
        stop_condition = max(1, network.num_vertices() // 10)
        lcc_sizes = [removal[3] for removal in dismantle(network, stop_condition)]

        assert lcc_sizes[-1] <= stop_condition, name
        assert all(size > stop_condition for size in lcc_sizes[:-1]), name


def test_deep_trees_and_isolated_nodes():
    num_nodes = 300_000
    nodes = np.arange(num_nodes - 1)
    ring = CoreGraph(num_nodes, np.stack([nodes, (nodes + 1) % (num_nodes - 1)], axis=1))

    assert len(core_hd(ring, num_nodes - 2)) == 1

    assert core_hd(CoreGraph(3, np.empty((0, 2), dtype=np.int64)), 1).tolist() == []
    assert core_hd(CoreGraph(3, np.array([[0, 1]])), 0).tolist() == [0, 1, 2]
