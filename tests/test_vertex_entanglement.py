"""The entanglement of each node is compared with its definition, computed one node at a time."""
import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.generation import complete_graph, remove_parallel_edges, remove_self_loops
from graph_tool.spectral import adjacency, laplacian
from threadpoolctl import threadpool_limits

from network_dismantling.utils.compare_originals import random_networks
from network_dismantling.vertex_entanglement.entanglement import (
    spectral_entropy,
    time_scales,
    vertex_entanglement_scores,
)

NETWORKS = [network for _, network in random_networks(9)]


def entropy(eigenvalues, scale):
    probabilities = np.exp(-scale * eigenvalues)
    probabilities /= probabilities.sum()
    probabilities = probabilities[probabilities > 0]

    return -(probabilities * np.log2(probabilities)).sum()


def simple_entanglement(network):
    """The definition. The network must be simple."""
    matrix, original = adjacency(network).toarray(), laplacian(network).toarray()
    with threadpool_limits(1):  # As the function under test: the eigenvectors must be the same
        eigenvalues, eigenvectors = np.linalg.eigh(original)
    scales = time_scales(eigenvalues[eigenvalues > 1e-9][0])

    scores = []
    for node in range(len(matrix)):
        near = np.append(np.flatnonzero(matrix[node]), node)
        clique = matrix.copy()
        num_pairs = len(near) * (len(near) - 1) / 2
        if num_pairs > 0:
            clique[np.ix_(near, near)] = matrix[np.ix_(near, near)].sum() / 2 / num_pairs
        np.fill_diagonal(clique, 0)

        change = np.diag(clique.sum(axis=0)) - clique - original
        new_eigenvalues = eigenvalues + np.diag(eigenvectors.T @ change @ eigenvectors)
        scores.append(min(entropy(new_eigenvalues, scale) - entropy(eigenvalues, scale) for scale in scales))

    return np.array(scores)


@pytest.mark.parametrize("network", NETWORKS)
def test_same_scores_as_the_definition(network):
    network = network.copy()
    remove_self_loops(network)
    remove_parallel_edges(network)

    assert vertex_entanglement_scores(network) == pytest.approx(simple_entanglement(network), abs=1e-9)


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_the_scores_do_not_depend_on_the_threads(network):
    expected = vertex_entanglement_scores(network).tolist()

    assert vertex_entanglement_scores(network, num_threads=4).tolist() == expected
    with threadpool_limits(4):
        assert vertex_entanglement_scores(network).tolist() == expected


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_self_loops_and_parallel_edges_are_ignored(network):
    expected = vertex_entanglement_scores(network).tolist()
    network = network.copy()
    network.add_edge_list([(node, node) for node in range(0, network.num_vertices(), 2)])
    network.add_edge_list(network.get_edges()[:10])

    assert vertex_entanglement_scores(network).tolist() == expected


def test_a_clique_does_not_change():
    network = complete_graph(5)
    network.add_vertex()  # Isolated

    assert vertex_entanglement_scores(network).tolist() == [0] * 6


def test_no_edges():
    network = Graph(directed=False)
    network.add_vertex(3)

    assert vertex_entanglement_scores(network).tolist() == [0] * 3


def test_the_entropy_of_negative_eigenvalues_does_not_overflow():
    eigenvalues = np.array([[-2.0, -2.0, 0.0, 5.0], [0.0, 0.0, 2.0, 7.0]])

    assert spectral_entropy(eigenvalues, 1e4).tolist() == pytest.approx([1, 1])
