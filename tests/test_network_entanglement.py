"""The entanglement of each node is compared with its definition, that needs the eigenvalues without each node."""
from logging import getLogger

import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.generation import complete_graph
from threadpoolctl import threadpool_limits

from network_dismantling.common.laplacian import simple_adjacency
from network_dismantling.common.scores import tie_scores
from network_dismantling.multiscale_entanglement import entanglement as module
from network_dismantling.multiscale_entanglement.entanglement import (
    NUM_TERMS,
    entanglement,
    rational_terms,
)
from network_dismantling.multiscale_entanglement.original import network_entanglement as original
from network_dismantling.registry import select_variants
from network_dismantling.utils.compare_originals import compare, random_networks

NETWORKS = [network for _, network in random_networks(9)]


def spectrum(matrix):
    return np.linalg.eigvalsh(np.diag(matrix.sum(axis=0)) - matrix)


def entropy(eigenvalues, time_scale):
    probabilities = np.exp(-time_scale * eigenvalues)
    probabilities /= probabilities.sum()
    probabilities = probabilities[probabilities > 1e-20]

    return -(probabilities * np.log2(probabilities)).sum()


def simple_entanglement(network, beta):
    """The definition, one node at a time."""
    matrix = simple_adjacency(network).toarray()
    eigenvalues = spectrum(matrix)
    time_scale = -np.log(beta) / eigenvalues[eigenvalues > 1e-9][0]

    scores = []
    for node, neighbors in enumerate(matrix):
        star = np.zeros([int(neighbors.sum()) + 2] * 2)
        star[0, 1:] = star[1:, 0] = 1
        without_node = np.delete(np.delete(matrix, node, axis=0), node, axis=1)
        scores.append(
            entropy(spectrum(without_node), time_scale) + entropy(spectrum(star), time_scale)
            - entropy(eigenvalues, time_scale)
        )

    return scores


def test_rational_terms():
    x = np.append(np.logspace(-12, 9, 1000), 0)
    points, exponential, product = rational_terms(NUM_TERMS)
    inverses = 1 / (x[:, None] + points)

    assert (inverses @ exponential).real == pytest.approx(np.exp(-x), abs=1e-13)
    assert (inverses @ product).real == pytest.approx(x * np.exp(-x), abs=1e-13)


@pytest.mark.parametrize("beta", [0.9, 0.33, 0.01])
@pytest.mark.parametrize("network", NETWORKS)
def test_same_scores_as_the_definition(network, beta):
    assert entanglement(network, beta) == pytest.approx(simple_entanglement(network, beta), abs=1e-9)


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_the_scores_do_not_depend_on_the_threads(network):
    expected = entanglement(network, 0.33).tolist()

    assert entanglement(network, 0.33, num_threads=4).tolist() == expected
    with threadpool_limits(4):
        assert entanglement(network, 0.33).tolist() == expected


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_the_ties_do_not_depend_on_the_order_of_the_nodes(network):
    order = np.random.default_rng(0).permutation(network.num_vertices())
    shuffled = Graph(directed=False)
    shuffled.add_vertex(network.num_vertices())
    shuffled.add_edge_list(order[network.get_edges()])
    _, expected = np.unique(entanglement(network, 0.01), return_inverse=True)
    _, ranks = np.unique(entanglement(shuffled, 0.01), return_inverse=True)

    assert ranks[order].tolist() == expected.tolist()


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_self_loops_and_parallel_edges_are_ignored(network):
    expected = entanglement(network, 0.33).tolist()
    network = network.copy()
    network.add_edge_list([(node, node) for node in range(0, network.num_vertices(), 2)])
    network.add_edge_list(network.get_edges()[:10])

    assert entanglement(network, 0.33).tolist() == expected


def test_large_degrees_are_split(monkeypatch):
    network = complete_graph(40)
    expected = entanglement(network, 0.33)
    monkeypatch.setattr(module, "MAX_ENTRIES", 1)

    assert entanglement(network, 0.33) == pytest.approx(expected, abs=1e-12)


def test_no_edges():
    network = Graph(directed=False)
    network.add_vertex(3)

    assert entanglement(network, 0.33).tolist() == [0] * 3


def test_tied_scores():
    scores = np.array([2, 1 + 1e-12, 1, 3, 1 - 1e-12])

    tied = tie_scores(scores, 1e-10)

    assert tied[1] == tied[2] == tied[4] == pytest.approx(1)
    assert tied[[0, 3]].tolist() == [2, 3]


@pytest.mark.parametrize("index", range(5))
def test_same_removals_as_the_original_code(index):
    network = NETWORKS[index]
    [variant] = select_variants("network_entanglement:beta=0.01")

    assert compare(network, variant, original, network.num_vertices() // 5)["outcome"] == "identical"


def test_the_original_code_has_only_three_values_of_beta():
    with pytest.raises(ValueError, match="0.9, 0.33, 0.01"):
        original(network=NETWORKS[0].copy(), stop_condition=1, logger=getLogger("dummy"),
                 generator_args={"beta": 0.5})
