"""Explosive Immunization must follow its own removal order, with both scores."""
import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.structure import vertex_percolation

from network_dismantling.EI.python_interface import explosive_immunization_scores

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


def removal_order(network: Graph, sigma: int) -> np.ndarray:
    # As many candidates as nodes: every node is evaluated, and the result is not random
    scores = explosive_immunization_scores(network, stop_condition=STOP_CONDITION, sigma=sigma, candidates=NUM_NODES)

    assert sorted(scores) == list(range(1, NUM_NODES + 1))

    return np.argsort(-scores)


def lcc_sizes(network: Graph, order: np.ndarray) -> np.ndarray:
    """Size of the LCC after each removal."""
    sizes, _ = vertex_percolation(network, order[::-1])

    return np.append(sizes[::-1][1:], 0)


def num_removals(network: Graph, order: np.ndarray) -> int:
    return int(np.argmax(lcc_sizes(network, order) <= STOP_CONDITION)) + 1


def test_the_order_is_not_the_one_of_the_ids(network):
    by_decreasing_id = np.arange(NUM_NODES)[::-1]

    for sigma in (1, 2):
        order = removal_order(network, sigma)

        assert not np.array_equal(order, by_decreasing_id)
        assert num_removals(network, order) < num_removals(network, by_decreasing_id)


def test_both_scores_remove_the_same_nodes_in_a_different_order(network):
    first, second = removal_order(network, sigma=1), removal_order(network, sigma=2)
    removed = num_removals(network, first)

    assert num_removals(network, second) == removed
    assert set(first[:removed]) == set(second[:removed])
    assert not np.array_equal(first[:removed], second[:removed])
