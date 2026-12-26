"""The dismantlers give the removals and the component sizes of a straightforward implementation.

The reference recomputes all the connected components after each removal, with graph-tool.
"""
import heapq
import logging

import numpy as np
import pytest
from graph_tool import Graph, GraphView
from graph_tool.collection import data as gt_collection
from graph_tool.generation import complete_graph, price_network
from graph_tool.structure import (
    kcore_decomposition,
    label_components,
    label_largest_component,
)

from network_dismantling.common import dismantlers, static_dismantlers
from network_dismantling.common.core import (
    Components,
    CoreGraph,
    to_core_graph,
    two_core_threshold_dismantler,
)
from network_dismantling.common.evaluation import evaluate_removals
from network_dismantling.common.removal import Removal


def prepare(network: Graph) -> Graph:
    network = Graph(network, directed=False)
    network.vertex_properties["static_id"] = network.new_vertex_property(
        "int", vals=np.arange(network.num_vertices())
    )
    return network


def random_network(num_nodes: int, num_edges: int, seed: int) -> Graph:
    """Random network, that may have self-loops, parallel edges and isolated nodes."""
    network = Graph(directed=False)
    network.add_vertex(num_nodes)
    network.add_edge_list(
        np.random.default_rng(seed).integers(0, num_nodes, size=(num_edges, 2))
    )
    return network


def star(num_leaves: int) -> Graph:
    return Graph([(0, leaf) for leaf in range(1, num_leaves + 1)], directed=False)


def cliques(num_cliques: int, size: int) -> Graph:
    """Disjoint cliques: all the components are the largest."""
    return Graph(
        [
            (clique * size + i, clique * size + j)
            for clique in range(num_cliques) for i in range(size) for j in range(i)
        ],
        directed=False,
    )


NETWORKS = {
    "star": lambda: star(20),
    "complete": lambda: complete_graph(15, directed=False),
    "cliques": lambda: cliques(num_cliques=4, size=6),
    "price": lambda: price_network(300, m=2, directed=False),
    "karate": lambda: gt_collection["karate"],
    "polbooks": lambda: gt_collection["polbooks"],
    "football": lambda: gt_collection["football"],
    "netscience": lambda: gt_collection["netscience"],
    **{
        f"random_{seed}": lambda seed=seed: random_network(60, 25 * (1 + seed % 4), seed)
        for seed in range(30)
    },
}


@pytest.fixture(params=NETWORKS)
def network(request) -> Graph:
    return prepare(NETWORKS[request.param]())


def degrees(network: Graph, **kwargs) -> tuple[np.ndarray, float]:
    """Predictor for the static dismantlers. Many nodes have the same score."""
    return network.get_total_degrees(network.get_vertices()).astype(float), 0.0


def by_degree(network: Graph, **kwargs):
    """Generator for the step-by-step dismantlers: nodes rejected are proposed again later."""
    scores, _ = degrees(network)
    pending = np.argsort(-scores, kind="stable").tolist()
    while pending:
        for node in pending:
            if (yield node, scores[node]) is not False:
                pending.remove(node)
                break
        else:
            return


def reference(network: Graph, stop_condition: int, lcc_only: bool) -> list[tuple[int, int, int]]:
    """Removed nodes, with the sizes of the LCC and of the SLCC after each removal."""
    scores, _ = degrees(network)
    is_present = np.ones(network.num_vertices(), dtype=bool)

    def component_sizes() -> tuple[np.ndarray, list[int]]:
        """Size of the component of each node (0 if removed), and sorted sizes."""
        labels, sizes = label_components(GraphView(network, vfilt=is_present))
        sizes = sizes if is_present.any() else np.zeros(1, dtype=int)
        return (
            np.where(is_present, sizes[np.where(is_present, labels.a, 0)], 0),
            sorted(sizes.tolist(), reverse=True) + [0, 0],
        )

    removals = []
    node_sizes, (lcc_size, *_) = component_sizes()
    while is_present.any():
        candidates = is_present & (node_sizes == lcc_size) if lcc_only else is_present
        node = int(np.argmax(np.where(candidates, scores, -1)))
        is_present[node] = False

        node_sizes, (lcc_size, slcc_size, *_) = component_sizes()
        removals.append((node, lcc_size, slcc_size))
        if lcc_size <= stop_condition:
            break

    return removals


def reference_two_core(network: Graph, stop_condition: int) -> list[tuple[int, int, int]]:
    """The dismantler of CoreGDM as it was in the review, where the cores were recomputed."""
    scores, _ = degrees(network)
    is_present = np.ones(network.num_vertices(), dtype=bool)
    removals = []

    def remove_best(mask: np.ndarray, scores: np.ndarray) -> bool:
        """Remove a node of the largest component among those of the mask. Return if it is over."""
        largest = label_largest_component(GraphView(network, vfilt=mask)).a.astype(bool)
        node = int(np.argmax(np.where(mask & largest, scores, -1)))
        is_present[node] = False

        _, sizes = label_components(GraphView(network, vfilt=is_present))
        lcc_size, slcc_size, *_ = sorted(sizes.tolist(), reverse=True) + [0, 0]
        removals.append((node, lcc_size, slcc_size))
        return lcc_size <= stop_condition

    def two_core() -> np.ndarray:
        view = GraphView(network, vfilt=is_present)
        return is_present & (kcore_decomposition(view).a > 1)

    while (mask := two_core()).any():
        if remove_best(mask, scores):
            return removals

    ranks = np.zeros(network.num_vertices())
    order = reference_tree_breaker(GraphView(network, vfilt=is_present), stop_condition)
    ranks[order] = np.arange(len(order), 0, -1)
    while is_present.any():
        if remove_best(is_present, ranks):
            break
    return removals


def reference_tree_breaker(forest: Graph, stop_condition: int) -> list[int]:
    """The tree breaker of https://github.com/abraunst/decycler, as it was in the review."""
    neighbors = {int(v): forest.get_all_neighbors(v).tolist() for v in forest.vertices()}
    present = {node for node in neighbors if neighbors[node]}
    size = {}

    def measure(node: int, parent: int | None) -> int:
        assert node not in size
        size[node] = 1 + sum(measure(k, node) for k in neighbors[node] if k != parent)
        return size[node]

    trees = [(-measure(node, None), node) for node in sorted(present) if node not in size]
    heapq.heapify(trees)

    order = []
    while trees:
        tree_size, node = heapq.heappop(trees)
        tree_size = -tree_size
        sender = None
        while True:
            branches = [(size[k], k) for k in neighbors[node] if k != sender and k in present]
            if not branches:
                break
            branch_size, largest = max(branches)
            if branch_size <= tree_size / 2:
                for k in neighbors[node]:
                    if size[k] > 1 and k in present:
                        heapq.heappush(trees, (-size[k], k))
                present.remove(node)
                order.append(node)
                if tree_size <= stop_condition:
                    return order
                break
            size[node] = 1 + sum(size[k] for k in neighbors[node] if k != largest and k in present)
            sender, node = node, largest
    return order


def as_tuples(removals: list[Removal]) -> list[tuple[int, int, int]]:
    assert [r.removal_num for r in removals] == list(range(1, len(removals) + 1))
    return [(r.node_id, r.lcc_size, r.slcc_size) for r in removals]


class TestAgainstReference:
    @pytest.mark.parametrize("stop_condition", [1, 5])
    @pytest.mark.parametrize("name", ["threshold_dismantler", "lcc_threshold_dismantler"])
    def test_static(self, network, name, stop_condition):
        removals, _, _ = getattr(static_dismantlers, name)(
            network, degrees, generator_args={}, stop_condition=stop_condition,
        )

        assert as_tuples(removals) == reference(
            network, stop_condition, lcc_only=name.startswith("lcc"),
        )
        scores, _ = degrees(network)
        assert [r.prediction for r in removals] == [scores[r.node_id] for r in removals]

    @pytest.mark.parametrize("stop_condition", [1, 5])
    @pytest.mark.parametrize("name", ["threshold_dismantler", "lcc_threshold_dismantler"])
    def test_step_by_step(self, network, name, stop_condition):
        removals, _, _ = getattr(dismantlers, name)(
            network.copy(), by_degree, generator_args={}, stop_condition=stop_condition,
        )

        assert as_tuples(removals) == reference(
            network, stop_condition, lcc_only=name.startswith("lcc"),
        )


class TestTwoCore:
    @pytest.mark.parametrize("stop_condition", [1, 2, 5, 20])
    def test_against_reference(self, network, stop_condition):
        removals, _, _ = static_dismantlers.two_core_threshold_dismantler(
            network, degrees, generator_args={}, stop_condition=stop_condition,
        )

        expected = reference_two_core(network, stop_condition)
        if Components(to_core_graph(network)).lcc_size > stop_condition:
            assert as_tuples(removals) == expected
        else:
            # There is nothing to dismantle, and the only node removed does not matter
            assert len(removals) == len(expected) == 1

    def test_trees_deeper_than_the_recursion_limit(self):
        num_nodes = 100_000
        path = CoreGraph(num_nodes, np.stack([np.arange(num_nodes - 1), np.arange(1, num_nodes)], 1))

        nodes, lcc_sizes, _ = two_core_threshold_dismantler(path, np.arange(0), num_nodes // 4)

        assert nodes[0] in (num_nodes // 2 - 1, num_nodes // 2)
        assert lcc_sizes[-1] <= num_nodes // 4
        assert len(nodes) == 3

    def test_order_without_a_node_of_the_two_core(self):
        triangle = CoreGraph(3, np.array([[0, 1], [1, 2], [2, 0]]))

        with pytest.raises(ValueError, match="missing"):
            two_core_threshold_dismantler(triangle, np.arange(0), 1)


def test_static_dismantlers_do_not_modify_the_network():
    network = prepare(random_network(60, 100, seed=0))
    edges = network.get_edges().tolist()

    for dismantler in (
            static_dismantlers.threshold_dismantler,
            static_dismantlers.lcc_threshold_dismantler,
            static_dismantlers.two_core_threshold_dismantler,
    ):
        dismantler(network, degrees, generator_args={}, stop_condition=1)

    assert network.get_edges().tolist() == edges


def test_removals_report_the_static_ids():
    network = prepare(star(5))
    static_ids = np.array([50, 40, 30, 20, 10, 0])
    network.vertex_properties["static_id"].a = static_ids

    static, _, _ = static_dismantlers.threshold_dismantler(network, degrees, {}, 1)
    dynamic, _, _ = dismantlers.threshold_dismantler(
        network, lambda network, **_: iter([(50, 5.0)]), {}, 1,
    )

    assert [r.node_id for r in static] == [r.node_id for r in dynamic] == [50]
    assert static[0].lcc_size == dynamic[0].lcc_size == 1


def test_early_stopping_appends_a_marker():
    network = prepare(complete_graph(10, directed=False))

    removals, _, _ = dismantlers.threshold_dismantler(
        network, by_degree, {}, stop_condition=1,
        early_stopping_auc=0, early_stopping_removals=3, logger=logging.getLogger(__name__),
    )

    assert [r.removal_num for r in removals] == [1, 2, 3, 4, -1]


def test_peak_dismantler_stops_at_the_transition():
    # Two cliques joined by a node: its removal gives an SLCC as large as the LCC
    network = cliques(num_cliques=2, size=6)
    bridge = network.add_vertex()
    network.add_edge_list([(bridge, 0), (bridge, 6)])
    network = prepare(network)

    def bridge_first(network, **kwargs):
        for node in (12, 0, 1):
            yield node, 1.0

    removals, _, _ = dismantlers.lcc_peak_dismantler(network, bridge_first, {}, stop_condition=1)

    assert as_tuples(removals) == [(12, 6, 6)]


class TestComponents:
    def test_removed_nodes_are_not_components(self):
        components = Components(to_core_graph(prepare(complete_graph(3, directed=False))))
        sizes = []
        for node in range(3):
            components.remove(node)
            sizes.append((components.lcc_size, components.slcc_size))

        assert sizes == [(2, 0), (1, 0), (0, 0)]

    def test_all_the_largest_components_are_the_lcc(self):
        components = Components(to_core_graph(prepare(cliques(num_cliques=2, size=3))))
        assert components.in_lcc(0) and components.in_lcc(5)

        components.remove(0)
        assert not components.in_lcc(0)
        assert not components.in_lcc(1)
        assert components.in_lcc(5)

    def test_invalid_removals_are_rejected(self):
        components = Components(to_core_graph(prepare(star(3))))
        components.remove(0)

        with pytest.raises(ValueError, match="already removed"):
            components.remove(0)
        for node in (-1, 4):
            with pytest.raises(IndexError):
                components.remove(node)

    def test_the_graph_outlives_its_python_reference(self):
        components = Components(CoreGraph(2, np.array([[0, 1]])))
        components.remove(0)
        assert components.lcc_size == 1

    def test_invalid_edges_are_rejected(self):
        with pytest.raises(ValueError):
            CoreGraph(2, np.array([[0, 2]]))

    def test_filtered_vertices_are_rejected(self):
        network = prepare(star(3))
        with pytest.raises(ValueError, match="filtered"):
            to_core_graph(GraphView(network, vfilt=lambda v: int(v) != 0))


class TestEvaluation:
    def test_metrics(self):
        removals = [
            Removal(1, 7, 0.9, lcc_size=8, slcc_size=1),
            Removal(2, 3, 0.8, lcc_size=4, slcc_size=3),
            Removal(3, 5, 0.7, lcc_size=2, slcc_size=3),
        ]

        assert evaluate_removals(removals) == {
            "rem_num": 3,
            "r_auc": pytest.approx((8 + 4 * 4 + 2) / 3),  # Simpson's rule
            "slcc_peak_at": 2,
            "lcc_size_at_peak": 4,
            "slcc_size_at_peak": 3,
        }

    def test_a_single_removal_has_no_area(self):
        assert evaluate_removals([Removal(1, 0, 1.0, 1, 0)])["r_auc"] == 0

    def test_no_removals(self):
        with pytest.raises(ValueError):
            evaluate_removals([])
