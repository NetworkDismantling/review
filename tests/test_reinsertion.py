"""Reinsertion: the compiled algorithms against a direct implementation of their definitions."""
import numpy as np
import pytest
from graph_tool import Graph

from network_dismantling.common.core import CoreGraph
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.greedy_reinsertion._native import ReinsertionCriterion, greedy_reinsertion
from network_dismantling.greedy_reinsertion.reinsertion_interface import (
    fewest_components,
    smallest_component,
    smallest_lcc,
)

# From the number and size of the components that a node would join, and the size of the LCC
CRITERIA = {
    ReinsertionCriterion.SMALLEST_COMPONENT: lambda sizes, lcc: 1 + sum(sizes),
    ReinsertionCriterion.FEWEST_COMPONENTS: lambda sizes, lcc: len(sizes),
    ReinsertionCriterion.SMALLEST_LCC: lambda sizes, lcc: max(lcc, 1 + sum(sizes)),
}


def _component_of(node, neighbors, present):
    component, stack = {node}, [node]
    while stack:
        for neighbor in neighbors[stack.pop()] & present - component:
            component.add(neighbor)
            stack.append(neighbor)

    return frozenset(component)


def direct_reinsertion(num_nodes, edges, removed, max_size, criterion):
    """At every step, evaluate all the removed nodes from scratch."""
    neighbors = [set() for _ in range(num_nodes)]
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)

    present = set(range(num_nodes)) - set(removed)
    candidates = list(removed)
    reinserted = []
    while len(candidates) > 1:
        component_of = {node: _component_of(node, neighbors, present) for node in present}
        lcc = max(map(len, component_of.values()), default=0)
        values = {}
        for node in candidates:
            sizes = [len(c) for c in {component_of[n] for n in neighbors[node] & present}]
            if 1 + sum(sizes) <= max_size:
                values[node] = CRITERIA[criterion](sizes, lcc)
        if not values:
            break

        best = min(values, key=values.get)  # The first of the equivalent ones
        candidates.remove(best)
        present.add(best)
        reinserted.append(best)

    return reinserted


@pytest.mark.parametrize("criterion", CRITERIA)
def test_random_graphs(criterion):
    rng = np.random.default_rng(0)
    for _ in range(300):
        num_nodes = int(rng.integers(2, 25))
        edges = rng.integers(0, num_nodes, (int(rng.integers(0, 3 * num_nodes)), 2))
        removed = rng.permutation(num_nodes)[:rng.integers(0, num_nodes + 1)]
        max_size = int(rng.integers(0, num_nodes + 1))

        result = greedy_reinsertion(CoreGraph(num_nodes, edges), removed, max_size, criterion)

        assert result.tolist() == direct_reinsertion(num_nodes, edges.tolist(), removed.tolist(), max_size, criterion)


@pytest.mark.parametrize("removed", [[-1], [3], [0, 0]])
def test_wrong_nodes_are_rejected(removed):
    graph = CoreGraph(3, np.empty((0, 2), dtype=np.int64))

    with pytest.raises(ValueError):
        greedy_reinsertion(graph, np.array(removed), 1, ReinsertionCriterion.SMALLEST_LCC)


def make_path(num_nodes, static_ids=None):
    network = Graph([(i, i + 1) for i in range(num_nodes - 1)], directed=False)
    network.vp["static_id"] = network.new_vertex_property("int", vals=static_ids or range(num_nodes))

    return network


@pytest.mark.parametrize("method", [smallest_component, fewest_components, smallest_lcc])
@pytest.mark.parametrize("ties, order, expected", [
    # Node 1, then node 5
    ("index", "original", [0, 0, 0, 1, 0, 0, 0]),
    # Node 3, the last one removed. The others do not fit anymore
    ("last_removed", "original", [0, 1, 0, 0, 0, 2, 0]),
    # Nodes 1 and 5 have the same degree
    ("last_removed", "degree", [0, 2, 0, 0, 0, 1, 0]),
])
def test_ties_and_order(method, ties, order, expected):
    """All the nodes would join two single nodes."""
    scores = method(make_path(7), [5, 1, 3], stop_condition=4, ties=ties, order=order)

    assert scores.tolist() == expected


def test_components_are_smaller_than_the_target():
    scores = smallest_component(make_path(7), [5, 1, 3], stop_condition=3, ties="index", order="original")

    assert scores.tolist() == [0, 2, 0, 1, 0, 3, 0]


def test_nodes_are_identified_by_static_id():
    network = make_path(7, static_ids=[60, 10, 50, 20, 40, 30, 0])

    scores = smallest_component(network, [30, 10, 20], stop_condition=4, ties="index", order="original")

    # The scores are by vertex index
    assert scores.tolist() == [0, 0, 0, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="Node 99 was removed, but it is not in the network"):
        smallest_component(network, [99], stop_condition=4, ties="index")


@pytest.mark.parametrize("arguments", [{"ties": "random"}, {"ties": "index", "order": "random"}])
def test_unknown_rules_are_rejected(arguments):
    with pytest.raises(ValueError, match="Unknown"):
        smallest_component(make_path(7), [5, 1, 3], stop_condition=4, **arguments)


def test_the_degree_counts_the_distinct_neighbors():
    # Node 0 has a self-loop and a parallel edge, node 3 has more neighbors
    network = Graph([(0, 0), (0, 1), (0, 1), (0, 2), (3, 1), (3, 2), (3, 4)], directed=False)

    assert removal_scores(network, removed=[0, 3], reinserted=[], order="degree").tolist() == [1, 0, 0, 2, 0]
