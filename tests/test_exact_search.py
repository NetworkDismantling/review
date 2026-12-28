"""The exact search, compared with the brute force, that tries all the combinations of nodes."""
import logging

import networkx as nx
import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.collection import data as collection

from network_dismantling.common.core import CoreGraph
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.exact_search._native import MAX_NODES, exact_search
from network_dismantling.exact_search.python_interface import exact_search as method
from network_dismantling.GDM._native import best_attacks
from network_dismantling.registry import find_variant
from network_dismantling.runner import run_grid

STEPS = 1_000_000


def core_graph(num_nodes: int, edges) -> CoreGraph:
    return CoreGraph(num_nodes, np.array(list(edges), dtype=np.int64).reshape(-1, 2))


def lcc_size(num_nodes: int, edges, removed) -> int:
    network = nx.Graph(list(edges))
    network.add_nodes_from(range(num_nodes))
    network.remove_nodes_from(removed)

    return max(map(len, nx.connected_components(network)), default=0)


def small_networks():
    random = np.random.default_rng(0)
    yield "empty", 6, []
    yield "complete", 8, nx.complete_graph(8).edges
    yield "star", 12, nx.star_graph(11).edges
    yield "path", 14, nx.path_graph(14).edges
    yield "ring", 13, nx.cycle_graph(13).edges
    yield "lattice", 16, nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4)).edges
    yield "two components", 14, [*nx.complete_graph(6).edges, *nx.path_graph(range(6, 14)).edges]
    for i in range(12):
        # With self-loops, parallel edges and isolated nodes
        num_nodes = int(random.integers(8, 16))
        yield f"random {i}", num_nodes, random.integers(0, num_nodes, (int(num_nodes * random.uniform(0.7, 2)), 2))


@pytest.mark.parametrize("num_nodes, edges", [
    pytest.param(num_nodes, [tuple(map(int, edge)) for edge in edges], id=name)
    for name, num_nodes, edges in small_networks()
])
def test_as_few_nodes_as_with_the_brute_force(num_nodes, edges):
    graph = core_graph(num_nodes, edges)
    fewest = {size: best_attacks(graph, size)[0] for size in range(num_nodes + 1)}

    for target in range(1, num_nodes + 1):
        removals_num, complete, removed = exact_search(graph, target, STEPS)

        assert complete
        assert removals_num == len(set(removed.tolist())) == min(k for k, lcc in fewest.items() if lcc <= target)
        assert lcc_size(num_nodes, edges, removed.tolist()) <= target


@pytest.mark.parametrize("num_nodes", [64, 65, MAX_NODES])
def test_all_the_nodes_of_the_largest_networks_are_considered(num_nodes):
    # A hub for each half: the last node, and that in the middle
    half = num_nodes // 2
    edges = [(half, i) for i in range(half)] + [(num_nodes - 1, i) for i in range(half, num_nodes - 1)]

    removals_num, complete, removed = exact_search(core_graph(num_nodes, edges), 1, STEPS)

    assert (removals_num, complete, sorted(removed.tolist())) == (2, True, [half, num_nodes - 1])


def test_each_removal_leaves_the_smallest_component():
    # Nodes 3 and 9 have to be removed: the second one is in the middle
    edges = nx.path_graph(14).edges

    removals_num, _, removed = exact_search(core_graph(14, edges), 5, STEPS)

    sizes = [lcc_size(14, edges, removed[:i + 1].tolist()) for i in range(removals_num)]
    assert removals_num == 2
    assert sizes[0] == min(lcc_size(14, edges, [node]) for node in removed.tolist())


def test_an_incomplete_search_gives_a_lower_bound():
    graph = core_graph(20, nx.complete_graph(20).edges)

    removals_num, complete, removed = exact_search(graph, 2, 10)

    assert not complete
    assert 0 < removals_num <= 18
    assert len(removed) == 0


def test_wrong_arguments():
    with pytest.raises(ValueError, match="more than 256 nodes"):
        exact_search(core_graph(MAX_NODES + 1, []), 1, STEPS)
    for arguments in ((0, STEPS), (1, 0)):
        with pytest.raises(ValueError, match="positive"):
            exact_search(core_graph(3, []), *arguments)


def test_the_method_removes_the_fewest_nodes():
    network = Graph(collection["karate"], directed=False)
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)

    def run(max_steps):
        return method(network=network.copy(), stop_condition=4, logger=logging.getLogger(__name__),
                      generator_args={"stop_condition": 4, "max_steps": max_steps})

    assert run(STEPS)["rem_num"] == 8  # As many as CoreHD
    with pytest.raises(RuntimeError, match=r"at least \d removals"):
        run(5)


def test_larger_networks_are_skipped(tmp_path, caplog):
    network = Graph([(0, i) for i in range(1, MAX_NODES + 1)], directed=False)
    path = tmp_path / "star.gt"
    network.save(str(path))
    store = RunStore(tmp_path / "runs")

    assert run_grid([path], [find_variant("exact_search"), find_variant("degree")], 0.1, store) == []

    assert store.read(columns=["method"])["method"].tolist() == ["degree"]
    assert "the method accepts 256" in caplog.text
