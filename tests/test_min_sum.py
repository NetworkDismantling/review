"""Min-Sum, compared with the output of the original programs (decycler, treebreaker.py and reverse-greedy)."""
import hashlib
import logging
from pathlib import Path

import numpy as np
import pytest
from graph_tool import Graph, GraphView
from graph_tool.collection import data as collection
from graph_tool.structure import label_components

from network_dismantling.common.removal import removal_node_ids
from network_dismantling.decycler import python_interface
from network_dismantling.decycler._native import decycling_set
from network_dismantling.decycler.python_interface import min_sum
from network_dismantling.registry import find_variant


def dismantle(network: Graph, variant: str, stop_condition: int) -> list[int]:
    network = network.copy()
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)
    run = find_variant(variant).run(network=network, stop_condition=stop_condition, logger=logging.getLogger(__name__))

    return removal_node_ids(run["removals"])


def make_network(num_nodes: int, edges: list[tuple[int, int]]) -> Graph:
    network = Graph(directed=False)
    network.add_vertex(num_nodes)
    network.add_edge_list(edges)

    return network


def find_decycling_set(network: Graph, seed: int = 1) -> list[int]:
    return decycling_set(network.num_vertices(), network.get_edges().astype("int64"), seed).tolist()


def make_large_network() -> Graph:
    nodes = np.arange(3000)
    network = Graph(directed=False)
    network.add_vertex(3000)
    # With loops and parallel edges
    network.add_edge_list(np.stack([nodes, (nodes * nodes * 7 + nodes // 3) % 3000], axis=1))
    network.add_edge_list(np.stack([nodes, (nodes * 37 + 11) % 3000], axis=1))

    return network


def without(network: Graph, removed: list[int]) -> Graph:
    is_present = network.new_vertex_property("bool", val=True)
    is_present.a[removed] = False

    return GraphView(network, vfilt=is_present)


@pytest.mark.parametrize("name, stop_condition, seed, removed, removed_with_reinsertion", [
    ("karate", 3, 1, [0, 2, 3, 5, 24, 32, 33, 1, 23, 4], [0, 1, 2, 3, 4, 5, 23, 24, 31, 32, 33]),
    ("karate", 3, 2, [0, 1, 2, 5, 25, 32, 33, 27, 3, 4], [0, 1, 2, 3, 4, 5, 25, 27, 29, 32, 33]),
    ("dolphins", 6, 1,
     [0, 1, 2, 6, 7, 13, 14, 18, 20, 27, 29, 33, 37, 45, 47, 49, 51, 57, 59, 42, 38, 9, 40, 30],
     [0, 1, 2, 6, 7, 9, 13, 14, 17, 20, 29, 30, 33, 37, 38, 40, 45, 47, 49, 51, 57, 59]),
])
def test_same_removals_as_the_original_code(name, stop_condition, seed, removed, removed_with_reinsertion):
    assert dismantle(collection[name], f"MS:seed={seed}", stop_condition) == removed
    assert dismantle(collection[name], f"MSR:seed={seed}", stop_condition) == removed_with_reinsertion


@pytest.mark.parametrize("variant, digest", {
    "MS:seed=1": "52491c3659eacbbc091520a194decd5cd38d241b606828db460a51bab793fa86",
    "MS:seed=2": "114badf714665767bab1d76a2080abbaf92cc4f9ac7a620d49fb4d488eaeb1a5",
    "MSR:seed=1": "4742a4b5fab03c4c7ed328ad10d9c2c52b9c16a6b57caddcd9c7fe665c2db33b",
    "MSR:seed=2": "9dbbc73479fae5e517b6f5703f2c552096cba7a77f77cdb684aa4f8bd4eaae6d",
}.items())
def test_same_removals_in_a_large_network(variant, digest):
    removed = dismantle(make_large_network(), variant, stop_condition=300)

    assert hashlib.sha256(np.array(removed, dtype="<i8").tobytes()).hexdigest() == digest


def test_the_default_seed_is_that_of_the_original_program():
    assert dismantle(collection["karate"], "MS", 3) == dismantle(collection["karate"], "MS:seed=1", 3)
    with pytest.raises(ValueError, match="less than 1"):
        find_variant("MS").method.parameters["seed"].parse("0")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_cycles_are_left(seed):
    network = make_large_network()
    removed = find_decycling_set(network, seed)
    left = without(network, removed)
    edges = {tuple(sorted(edge)) for edge in left.get_edges().tolist() if edge[0] != edge[1]}
    components, _ = label_components(left)

    assert removed == sorted(set(removed))
    assert len(edges) == left.num_vertices() - len(np.unique(components.fa))


def test_the_last_node_is_not_needed():
    """As in the original code: the reinsertion starts from all of them."""
    network = make_large_network()
    removed = min_sum(network, 300, 1).tolist()
    _, sizes = label_components(without(network, removed[:-1]))

    assert max(sizes) <= 300


def test_networks_without_cycles():
    path = make_network(7, [(i, i + 1) for i in range(6)])
    assert find_decycling_set(path) == []
    # The center, then that of one of the two halves
    assert min_sum(path, 3, 1).tolist() == [3, 1]
    # Only isolated nodes are left: there is nothing more to break
    star = make_network(5, [(0, i) for i in range(1, 5)])
    assert min_sum(star, 1, 1).tolist() == [0]

    for num_nodes in (0, 1, 3):
        assert min_sum(make_network(num_nodes, []), 1, 1).tolist() == []


def test_loops_and_parallel_edges_are_not_cycles():
    pairs = make_network(4, [(0, 1), (1, 0), (2, 2), (2, 3)])

    assert find_decycling_set(pairs) == []
    assert min_sum(pairs, 1, 1).tolist() == [0, 2]


def test_failure_to_converge(monkeypatch):
    monkeypatch.setattr(python_interface, "decycling_set", lambda *_: np.array([], dtype="int64"))

    with pytest.raises(RuntimeError, match="still are cycles"):
        min_sum(make_network(3, [(0, 1), (1, 2), (2, 0)]), 1, 1)


@pytest.mark.parametrize("num_nodes, edge", [(2, (0, 2)), (2, (-1, 0)), (-1, (0, 0))])
def test_wrong_networks(num_nodes, edge):
    with pytest.raises(ValueError):
        decycling_set(num_nodes, np.array([edge]), 1)


def test_the_compiled_module_does_not_use_the_core():
    """Their licenses do not allow to link them: see native/CMakeLists.txt."""
    sources = list((Path(__file__).parents[1] / "network_dismantling/decycler/native").iterdir())

    assert sources
    for path in sources:
        text = path.read_text()
        assert "ndbench/" not in text and "ndbench::" not in text and "ndbench_" not in text, path
