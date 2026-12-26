"""Tests for the node-to-edge score transform."""
import numpy as np
from graph_tool import Graph

from network_dismantling.common.from_node_to_edge import from_node_to_edge_heuristic


def get_eigenvector(network, **kwargs):
    return network.get_out_degrees(network.get_vertices()).astype(float)


def test_default_operator_sums_endpoint_scores():
    network = Graph([(0, 1), (1, 2), (1, 3)], directed=False)

    predictor = from_node_to_edge_heuristic(get_eigenvector)
    edge_values, _ = next(predictor(network, get_eigenvector))

    np.testing.assert_array_equal(edge_values, [4, 4, 4])


def test_name_keeps_the_whole_heuristic_name():
    # str.lstrip("get_") would also strip the leading "e" of "eigenvector"
    assert from_node_to_edge_heuristic(get_eigenvector).__name__ == "get_edge_oadd_eigenvector"
