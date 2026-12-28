"""The faster code must give the same scores, to the last bit: the order of similar nodes depends on it."""
import numpy as np
import pytest
from graph_tool.spectral import laplacian
from scipy.linalg import eigvalsh
from threadpoolctl import threadpool_limits

from network_dismantling.multiscale_entanglement.eigenvalues import symmetric_eigenvalues
from network_dismantling.multiscale_entanglement.entanglement_functions import (
    entanglement,
    get_entropy,
    remove_node,
    star_laplacian,
)
from network_dismantling.utils.compare_originals import random_networks

NETWORKS = [network for _, network in random_networks(9)]


@pytest.mark.parametrize("size", [1, 2, 3, 50, 301])
def test_same_eigenvalues_as_scipy(size):
    matrix = np.random.default_rng(size).normal(size=(size, size))
    matrix += matrix.T
    original = matrix.copy()

    with threadpool_limits(1):
        assert symmetric_eigenvalues(matrix).tolist() == eigvalsh(matrix).tolist()
    assert (matrix == original).all()


def test_wrong_matrices():
    for shape in ((0, 0), (2, 3)):
        with pytest.raises(ValueError, match="square matrix"):
            symmetric_eigenvalues(np.ones(shape))


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_a_node_is_removed_from_the_laplacian_matrix(network):
    matrix = laplacian(network).toarray()
    for node in (0, network.num_vertices() // 2, network.num_vertices() - 1):
        reduced = network.copy()
        reduced.remove_vertex(node, fast=True)

        assert (remove_node(matrix, node) == laplacian(reduced).toarray()).all()


def simple_entanglement(network, beta):
    """The definition, one node at a time."""
    eigenvalues = eigvalsh(laplacian(network).toarray())
    time = -np.log(beta) / eigenvalues[eigenvalues > 1e-12][0]
    scores = []
    for node in network.iter_vertices():
        star = star_laplacian(network.get_out_degrees([node])[0] + 1)
        reduced = network.copy()
        reduced.remove_vertex(node, fast=True)
        entropies = [get_entropy(eigvalsh(matrix), time) for matrix in (laplacian(reduced).toarray(), star)]
        scores.append(entropies[0] + entropies[1] - get_entropy(eigenvalues, time))

    return scores


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_the_scores_do_not_depend_on_the_threads(network):
    with threadpool_limits(1):
        expected = simple_entanglement(network, 0.33)

    assert entanglement(network, 0.33).tolist() == expected
    assert entanglement(network, 0.33, num_threads=4).tolist() == expected
