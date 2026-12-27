"""Brute force on small networks, from which GDM learns."""
from decimal import Decimal
from itertools import combinations

import networkx as nx
import numpy as np
import pytest
from graph_tool import Graph, load_graph

from network_dismantling.common.core import CoreGraph
from network_dismantling.GDM._native import best_attacks
from network_dismantling.GDM.dataset_generator import add_target, best_attack_frequencies


def reference(network: nx.Graph, removals_num: int):
    attacks = {}
    for attack in combinations(network, removals_num):
        left = network.subgraph(set(network) - set(attack))
        lcc_size = max(map(len, nx.connected_components(left)), default=0)
        attacks.setdefault(lcc_size, []).append(attack)
    best = min(attacks)

    return best, len(attacks[best]), [sum(node in attack for attack in attacks[best]) for node in network]


def core_graph(network: nx.Graph) -> CoreGraph:
    return CoreGraph(len(network), np.array(network.edges, dtype=np.int64).reshape(-1, 2))


@pytest.mark.parametrize("seed", range(5))
def test_same_attacks_as_a_simple_implementation(seed):
    network = nx.gnp_random_graph(9, 0.1 + 0.1 * seed, seed=seed)

    for removals_num in range(10):
        lcc_size, num_attacks, occurrences = best_attacks(core_graph(network), removals_num)
        assert (lcc_size, num_attacks, occurrences.tolist()) == reference(network, removals_num)


@pytest.mark.parametrize("num_nodes", [63, 64])
def test_the_largest_networks(num_nodes):
    """The highest bit is used too."""
    star = nx.relabel_nodes(nx.star_graph(num_nodes - 1), {0: num_nodes - 1, num_nodes - 1: 0}, copy=True)
    graph = CoreGraph(num_nodes, np.array(star.edges, dtype=np.int64))

    lcc_size, num_attacks, occurrences = best_attacks(graph, 1)
    assert (lcc_size, num_attacks, np.flatnonzero(occurrences).tolist()) == (1, 1, [num_nodes - 1])
    assert best_attacks(graph, 0)[:2] == (num_nodes, 1)
    assert best_attacks(graph, num_nodes)[:2] == (0, 1)


def test_wrong_arguments():
    with pytest.raises(ValueError, match="more than 64 nodes"):
        best_attacks(CoreGraph(65, np.empty((0, 2), dtype=np.int64)), 1)
    for removals_num in (-1, 4):
        with pytest.raises(ValueError, match="number of removals"):
            best_attacks(CoreGraph(3, np.empty((0, 2), dtype=np.int64)), removals_num)
    with pytest.raises(ValueError, match="Either"):
        best_attack_frequencies(Graph(3, directed=False), stop_condition=1, removals_num=1)


def test_the_fewest_removals_that_reach_the_target_are_chosen():
    path = Graph([(i, i + 1) for i in range(6)], directed=False)

    assert best_attack_frequencies(path, stop_condition=7).tolist() == [0] * 7
    assert best_attack_frequencies(path, stop_condition=3).tolist() == [0, 0, 0, 1, 0, 0, 0]
    # Two removals leave 5 nodes in 3 components: the best size is 2
    expected = [0, 1 / 3, 2 / 3, 0, 2 / 3, 1 / 3, 0]
    assert best_attack_frequencies(path, stop_condition=2).tolist() == pytest.approx(expected)


def test_the_target_is_added_to_a_copy_of_the_network(tmp_path):
    path = tmp_path / "path.graphml"
    Graph([(i, i + 1) for i in range(4)], directed=False).save(str(path))
    original = path.read_bytes()
    output = tmp_path / "output"
    output.mkdir()

    saved = load_graph(str(add_target(path, output, threshold=Decimal("0.4"), removals_num=None)))

    assert saved.vertex_properties["t_0.4"].a.tolist() == [0, 0, 1, 0, 0]
    assert path.read_bytes() == original
