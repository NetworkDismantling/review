"""The scores are compared with the formula of the paper, and with the dynamics that defines them."""
from logging import getLogger

import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.generation import complete_graph, remove_parallel_edges, remove_self_loops
from graph_tool.spectral import adjacency
from scipy.sparse import csr_array
from threadpoolctl import threadpool_limits

from network_dismantling.domirank.domirank import MAX_DENSE_NODES, domirank_scores, lowest_eigenvalue
from network_dismantling.domirank.original import run_program
from network_dismantling.domirank.python_interface import domirank
from network_dismantling.registry import select_variants
from network_dismantling.utils.compare_originals import random_networks

NETWORKS = [network for _, network in random_networks(10)]
SIGMAS = [0.01, 0.5, 0.99, 0.9999]


def simple_matrix(network):
    network = network.copy()
    remove_self_loops(network)
    remove_parallel_edges(network)

    return adjacency(network).toarray()


def star(num_nodes):
    network = Graph(directed=False)
    network.add_edge_list([(0, leaf) for leaf in range(1, num_nodes)])

    return network


@pytest.mark.parametrize("sigma", SIGMAS)
@pytest.mark.parametrize("network", [*NETWORKS, complete_graph(30), complete_graph(300), star(20), star(500)])
def test_same_scores_as_the_formula(network, sigma):
    matrix = simple_matrix(network)
    competition = sigma / -np.linalg.eigvalsh(matrix)[0]
    expected = np.linalg.solve(np.eye(len(matrix)) + competition * matrix, competition * matrix.sum(axis=1))

    scale = np.abs(expected).max()
    assert domirank_scores(network, sigma) == pytest.approx(expected, abs=1e-8 * scale)


@pytest.mark.parametrize("network", NETWORKS[:5])
def test_the_scores_are_the_stationary_state_of_the_dynamics(network):
    matrix = simple_matrix(network)
    competition = 0.5 / -np.linalg.eigvalsh(matrix)[0]
    state, step = np.zeros(len(matrix)), 0.05
    for _ in range(5000):
        state += step * (competition * matrix @ (1 - state) - state)

    assert domirank_scores(network, 0.5) == pytest.approx(state, abs=1e-9)


@pytest.mark.parametrize("network", NETWORKS)
def test_without_competition_the_order_is_by_degree(network):
    degree = simple_matrix(network).sum(axis=1)
    order = np.argsort(-domirank_scores(network, 1e-6), kind="stable")

    assert (np.diff(degree[order]) <= 0).all()


@pytest.mark.parametrize("network", [NETWORKS[1], NETWORKS[9]])
def test_the_scores_do_not_depend_on_the_threads(network):
    expected = domirank_scores(network, 0.9).tolist()

    with threadpool_limits(4):
        assert domirank_scores(network, 0.9).tolist() == expected


@pytest.mark.parametrize("num_nodes", [20, MAX_DENSE_NODES + 100])
@pytest.mark.parametrize("sigma", SIGMAS)
def test_equivalent_nodes_have_the_same_score(num_nodes, sigma):
    assert len(set(domirank_scores(star(num_nodes), sigma)[1:])) == 1
    assert len(set(domirank_scores(complete_graph(num_nodes), sigma))) == 1


@pytest.mark.parametrize("num_nodes", [MAX_DENSE_NODES, MAX_DENSE_NODES + 1])
def test_lowest_eigenvalue(num_nodes):
    # An even ring, where a constant vector is an eigenvector
    ring = np.roll(np.eye(2 * num_nodes), 1, axis=0)

    assert lowest_eigenvalue(csr_array(ring + ring.T)) == pytest.approx(-2)
    assert lowest_eigenvalue(csr_array(np.ones((num_nodes,) * 2) - np.eye(num_nodes))) == pytest.approx(-1)


@pytest.mark.parametrize("network", NETWORKS)
def test_the_code_of_the_authors_gives_nearly_the_same_scores(network):
    # Closer to the limit of sigma, it stops too early
    for sigma in (0.1, 0.5):
        result = run_program(
            network=network.copy(), stop_condition=1, generator_args={"sigma": sigma}, logger=getLogger("dummy"),
        )
        scores = domirank_scores(network, sigma)
        # Node, score
        removed, approximate = np.array([removal[1:3] for removal in result["removals"]]).T

        assert approximate == pytest.approx(scores[removed.astype(int)], abs=1e-3 * np.abs(scores).max())


def test_without_edges():
    network = Graph(directed=False)
    network.add_vertex(3)
    network.add_edge(0, 0)

    assert domirank_scores(network, 0.5).tolist() == [0] * 3


@pytest.mark.parametrize("sigma", [0.0, 1.0, -0.5])
def test_invalid_competition(sigma):
    with pytest.raises(ValueError, match="sigma"):
        domirank_scores(NETWORKS[0], sigma)
    with pytest.raises(ValueError, match="sigma"):
        select_variants(f"domirank:sigma={sigma}")


def test_all_the_values_of_sigma_are_tried():
    combinations = domirank.tuned_combinations({})

    assert len(combinations) == 100
    assert domirank.tuned_combinations({"sigma": 0.123}) == [{"sigma": 0.123}]
