"""The scores computed again after each removal, compared with those of graph-tool on what is left."""
import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.centrality import betweenness, pagerank
from graph_tool.collection import data as collection
from graph_tool.generation import circular_graph, lattice
from graph_tool.spectral import adjacency
from graph_tool.structure import label_components

from network_dismantling.common.core import to_core_graph
from network_dismantling.heuristics._native import NodeMetric, rescored_removals

# Relative difference between scores that this test considers equal
TOLERANCE = 1e-7


def random_network(num_nodes: int, num_edges: int, seed: int) -> Graph:
    edges = np.random.default_rng(seed).integers(0, num_nodes, (num_edges, 2))
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    network = Graph(directed=False)
    network.add_vertex(num_nodes)
    network.add_edge_list(edges)

    return network


def random_tree(num_nodes: int, seed: int) -> Graph:
    random = np.random.default_rng(seed)

    return Graph([(node, int(random.integers(0, node))) for node in range(1, num_nodes)], directed=False)


def karate() -> Graph:
    network = Graph(collection["karate"], prune=True)
    network.set_directed(False)

    return network


NETWORKS = {
    "sparse, with many components": lambda: random_network(60, 50, seed=1),
    "random": lambda: random_network(60, 120, seed=2),
    "dense": lambda: random_network(20, 150, seed=3),
    "tree": lambda: random_tree(50, seed=4),
    # Many nodes have the same score
    "lattice": lambda: lattice([7, 7]),
    "ring": lambda: circular_graph(40, 2),
    "karate": karate,
}


def eigenvector(network: Graph) -> np.ndarray:
    """Leading eigenvectors of the components with the highest eigenvalue. 0 for the other nodes."""
    matrix = adjacency(network).toarray()
    labels = label_components(network)[0].a
    solutions = []
    for label in np.unique(labels):
        nodes = np.flatnonzero(labels == label)
        eigenvalues, eigenvectors = np.linalg.eigh(matrix[np.ix_(nodes, nodes)])
        solutions.append((eigenvalues[-1], nodes, np.abs(eigenvectors[:, -1])))

    highest = max(eigenvalue for eigenvalue, _, _ in solutions)
    scores = np.zeros(len(matrix))
    for eigenvalue, nodes, solution in solutions:
        if eigenvalue >= highest * (1 - TOLERANCE):
            scores[nodes] = solution / solution.max()

    return scores


SCORES = {
    NodeMetric.DEGREE: lambda network: network.get_out_degrees(network.get_vertices()),
    NodeMetric.PAGERANK: lambda network: pagerank(network, epsilon=1e-14).a,
    NodeMetric.EIGENVECTOR: eigenvector,
    NodeMetric.BETWEENNESS: lambda network: betweenness(network, norm=False)[0].a,
}


def expected_removals(network: Graph, metric: NodeMetric, stop_condition: int) -> list[int]:
    network = network.copy()
    removed = []
    while label_components(network)[1].max() > stop_condition:
        scores = np.array(SCORES[metric](network), dtype=float)
        # Without edges, they still are in the network
        scores[removed] = -1
        best = int(np.flatnonzero(scores >= scores.max() * (1 - TOLERANCE))[0])
        network.clear_vertex(network.vertex(best))
        removed.append(best)

    return removed


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("metric", SCORES, ids=lambda metric: metric.name)
def test_the_best_node_of_what_is_left_is_removed(metric, name):
    network = NETWORKS[name]()
    # Without edges all the scores are equal, also those of the removed nodes
    stop_condition = 2

    removed = rescored_removals(to_core_graph(network), metric, stop_condition)

    assert removed.tolist() == expected_removals(network, metric, stop_condition)


def test_the_result_does_not_depend_on_the_number_of_threads():
    # Large enough to use them
    graph = to_core_graph(random_network(800, 2400, seed=5))
    stop_condition = 700

    removed = rescored_removals(graph, NodeMetric.BETWEENNESS, stop_condition, num_threads=1)

    assert len(removed) > 10
    for num_threads in (2, 5):
        assert np.array_equal(removed, rescored_removals(graph, NodeMetric.BETWEENNESS, stop_condition, num_threads))


@pytest.mark.parametrize("metric", SCORES, ids=lambda metric: metric.name)
def test_limits(metric):
    assert len(rescored_removals(to_core_graph(Graph(directed=False)), metric, 0)) == 0

    star = to_core_graph(Graph([(3, node) for node in range(8) if node != 3], directed=False))
    assert len(rescored_removals(star, metric, 8)) == 0
    assert rescored_removals(star, metric, 1).tolist() == [3]
    # Then the others, one at a time
    assert rescored_removals(star, metric, 0).tolist() == [3, 0, 1, 2, 4, 5, 6, 7]

    with pytest.raises(ValueError, match="thread"):
        rescored_removals(star, metric, 1, num_threads=0)
