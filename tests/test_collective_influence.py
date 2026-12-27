"""Collective Influence, compared with the output of the original C code (CI_HEAP.c)."""
import hashlib

import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.collection import data as collection

from network_dismantling.CI._native import collective_influence
from network_dismantling.common.core import CoreGraph, to_core_graph

# Vertices, in order of removal. The target size of the LCC is 4
KARATE_REMOVALS = {
    0: [33, 32, 0, 1, 2, 3, 31, 23, 5],
    1: [33, 32, 0, 1, 2, 25, 24, 5],
    2: [33, 32, 0, 1, 2, 23, 10, 16, 26, 12, 7, 13, 30, 27, 15, 11, 22, 21, 20, 9, 18, 17, 14],
    3: [33, 32, 0, 2, 23, 24, 30, 3, 25, 16, 28, 7, 29, 13, 12, 15, 11, 22, 9, 20, 18],
}
# Number of removals and digest of their sequence, for the network of 3000 nodes
LARGE_NETWORK_REMOVALS = {
    1: (780, "bae00a19f0e98b4de896086e5485f179e200289fd957b75300f553ad17d69cff"),
    2: (753, "aa607eb0d1098135a4b9053783c19bff6c57c13e8c8dd3cac2b59a4398e99523"),
    3: (761, "548bb07679d610f179f51ef00d2d83d097cf16103e42c2be5423bbb898e3fb0c"),
}


def edges_with_loops_and_repetitions(num_nodes: int) -> np.ndarray:
    nodes = np.arange(num_nodes)

    return np.concatenate([
        np.stack([nodes, (nodes * nodes * 7 + nodes // 3) % num_nodes], axis=1),
        np.stack([nodes, (nodes * 37 + 11) % num_nodes], axis=1),
    ])


@pytest.mark.parametrize("l", KARATE_REMOVALS)
def test_same_removals_as_the_original_code(l):
    graph = to_core_graph(collection["karate"])

    assert collective_influence(graph, l, stop_condition=4).tolist() == KARATE_REMOVALS[l]


@pytest.mark.parametrize("l", LARGE_NETWORK_REMOVALS)
def test_same_removals_in_a_large_network(l):
    # With more than 1000 nodes, the reinsertion puts back more than one at a time
    graph = CoreGraph(3000, edges_with_loops_and_repetitions(3000))
    num_removals, digest = LARGE_NETWORK_REMOVALS[l]

    removed = collective_influence(graph, l, stop_condition=300)

    assert len(removed) == num_removals
    assert hashlib.sha256(removed.astype("<i8").tobytes()).hexdigest() == digest


def test_limits():
    assert len(collective_influence(to_core_graph(Graph(directed=False)), 2, 0)) == 0

    path = to_core_graph(Graph([(0, 1), (1, 2)], directed=False))
    assert len(collective_influence(path, 1, stop_condition=3)) == 0
    assert sorted(collective_influence(path, 1, stop_condition=0)) == [0, 1, 2]

    with pytest.raises(ValueError, match="negative"):
        collective_influence(path, -1, stop_condition=1)
