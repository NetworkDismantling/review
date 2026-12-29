"""GND and EGND, compared with the output of the original C++ code (GND.cpp, EnsembleGND.cpp)."""
import hashlib
import logging

import numpy as np
import pytest
from graph_tool import Graph
from graph_tool.collection import data as collection

from network_dismantling.common.core import CoreGraph, to_core_graph
from network_dismantling.common.removal import removal_node_ids
from network_dismantling.EGND.python_interface import EGND
from network_dismantling.GND._native import ensemble_gnd_run, ensemble_seeds, gnd
from network_dismantling.GND.python_interface import AUTHORS_SEED, GND


def make_large_network() -> CoreGraph:
    nodes = np.arange(3000)

    return CoreGraph(3000, np.concatenate([
        # With loops and parallel edges
        np.stack([nodes, (nodes * nodes * 7 + nodes // 3) % 3000], axis=1),
        np.stack([nodes, (nodes * 37 + 11) % 3000], axis=1),
    ]))


def digest(removed: np.ndarray) -> str:
    return hashlib.sha256(removed.astype("<i8").tobytes()).hexdigest()


def dismantle(method, network: Graph, stop_condition: int, **parameters) -> list[int]:
    network = network.copy()
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)
    run = method(network=network, stop_condition=stop_condition,
                 generator_args={"stop_condition": stop_condition, **parameters},
                 logger=logging.getLogger(__name__))

    return removal_node_ids(run["removals"])


@pytest.mark.parametrize("stop_condition, removals", {
    4: [33, 0, 2, 1, 23, 31, 29, 32, 5],
    10: [33, 0, 2, 1, 23, 31],
}.items())
def test_same_removals_as_the_original_code(stop_condition, removals):
    assert dismantle(GND, collection["karate"], stop_condition, seed=AUTHORS_SEED) == removals


@pytest.mark.parametrize("seed, removals", {
    0: [33, 0, 2, 1, 23, 31, 29, 32, 6],
    3: [33, 0, 2, 1, 23, 31, 29, 15, 32, 5],
}.items())
def test_same_removals_as_the_original_code_with_other_seeds(seed, removals):
    assert dismantle(GND, collection["karate"], 4, seed=seed) == removals


@pytest.mark.parametrize("stop_condition, num_removals, expected_digest", [
    (30, 1004, "b3ff8f4b21f5ee04c0bde59f3cd93ae26973a670eecb3b938d486d34d3410bb7"),
    (300, 915, "59da44dacb37c641665f901d6b43de63958733a92aaf4722861636d974d6dc98"),
])
def test_same_removals_in_a_large_network(stop_condition, num_removals, expected_digest):
    removed = gnd(make_large_network(), stop_condition, AUTHORS_SEED)

    assert len(removed) == num_removals
    assert digest(removed) == expected_digest


def test_same_runs_as_the_original_ensemble():
    graph = to_core_graph(collection["karate"])
    seeds = ensemble_seeds(5, AUTHORS_SEED)

    assert seeds.tolist() == [4, 21, 24, 6, 8]
    assert [ensemble_gnd_run(graph, 4, seed).tolist() for seed in seeds] == [
        [33, 0, 2, 1, 23, 31, 29, 22, 20, 18, 5, 32],
        [33, 0, 2, 1, 23, 31, 29, 22, 14, 15, 5, 32],
        [33, 0, 2, 1, 32, 23, 5, 24],
        [33, 0, 2, 1, 23, 31, 29, 20, 32, 5],
        [33, 0, 2, 1, 32, 23, 5, 31],
    ]


def test_same_runs_of_the_ensemble_in_a_large_network():
    removed = [ensemble_gnd_run(make_large_network(), 300, seed) for seed in ensemble_seeds(3, AUTHORS_SEED)]

    assert [len(run) for run in removed] == [999, 920, 939]
    assert digest(removed[1]) == "f82e955728d27aba4cfe809a18c4559dbfd6c962f72703f00a2fba0742530818"


def test_the_ensemble_keeps_the_first_of_the_shortest_runs():
    assert dismantle(EGND, collection["karate"], 4, runs=5, seed=AUTHORS_SEED) == [33, 0, 2, 1, 32, 23, 5, 24]


def test_the_seed_of_the_ensemble_changes_those_of_its_runs():
    assert ensemble_seeds(5, 1).tolist() == ensemble_seeds(5, 1).tolist() != ensemble_seeds(5, AUTHORS_SEED).tolist()


def test_a_component_that_cannot_be_split_is_an_error():
    # The value of the center of a star should be 0. In most stars the rounding gives it a sign, but not here
    star = CoreGraph(10, np.array([[0, leaf] for leaf in range(1, 10)]))

    with pytest.raises(RuntimeError, match="cannot split a component of 10 nodes"):
        gnd(star, 1, AUTHORS_SEED)


def test_nothing_to_remove():
    graph = CoreGraph(4, np.array([[0, 1], [2, 3]]))

    assert gnd(graph, 2, AUTHORS_SEED).tolist() == []
    assert ensemble_gnd_run(graph, 2, seed=1).tolist() == []
    with pytest.raises(ValueError, match="at least one run"):
        ensemble_seeds(0, AUTHORS_SEED)
