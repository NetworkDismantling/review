"""The dismantler CLI stores every run, resumes, and passes the dependencies to the methods."""
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from graph_tool import Graph

from network_dismantling import DismantlingMethod, MethodVariant, dismantling_methods
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.removal import Removal
from network_dismantling.common.storage.run_frame import read_run_frame
from network_dismantling.common.storage.run_store import METRIC_COLUMNS, REMOVAL_COLUMNS, RunStore, removals_from_row
from network_dismantling.dismantler import dismantle_network, make_run_record

STAR_SIZE = 10


@pytest.fixture
def network_path(tmp_path):
    """A star: removing node 0 is enough."""
    network = Graph([(0, i) for i in range(1, STAR_SIZE)], directed=False)
    path = tmp_path / "star.gt"
    network.save(str(path))

    return path


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "runs")


def make_method(key, calls, depends_on=None, error=None):
    def function(network, **kwargs):
        calls.append((key, kwargs))
        if error is not None:
            raise error
        removals = [Removal(np.int64(1), np.int64(0), np.float32(0.5), np.int64(1), np.int64(1))]
        return {"removals": np.array(removals, dtype=object), "r_auc": np.float64(0), "rem_num": 1,
                "slcc_peak_at": 1, "lcc_size_at_peak": 1, "slcc_size_at_peak": 1, "prediction_time": None}

    function.__name__ = key

    return MethodVariant(DismantlingMethod(function=function, short_name=key, depends_on=depends_on))


def test_run_is_stored_and_not_repeated(network_path, store):
    calls = []
    method = make_method("star_center", calls)

    assert dismantle_network(network_path, [method], threshold=0.1, output_store=store) == []
    assert dismantle_network(network_path, [method], threshold=0.1, output_store=store) == []

    assert len(calls) == 1
    [row] = store.read(columns=METRIC_COLUMNS + REMOVAL_COLUMNS).to_dict("records")
    assert (row["network"], row["network_size"], row["method"]) == ("star", STAR_SIZE, "star_center")
    assert row["provenance"] is not None
    assert removals_from_row(row) == [Removal(1, 0, 0.5, 1, 1)]


def test_another_threshold_or_network_is_another_run(network_path, store):
    calls = []
    method = make_method("star_center", calls)
    dismantle_network(network_path, [method], threshold=0.1, output_store=store)

    dismantle_network(network_path, [method], threshold=0.2, output_store=store)
    # Same name, different content
    Graph([(0, i) for i in range(1, STAR_SIZE + 1)], directed=False).save(str(network_path))
    dismantle_network(network_path, [method], threshold=0.1, output_store=store)

    assert len(calls) == 3
    assert len(store.completed_run_ids()) == 3


def test_runs_of_other_stores_are_not_repeated(network_path, store, tmp_path):
    calls = []
    base = make_method("base", calls)
    dismantle_network(network_path, [base], threshold=0.1, output_store=store)
    other = RunStore(tmp_path / "other")
    derived = make_method("derived", calls, depends_on="base")

    with patch.dict(dismantling_methods, {"base": base.method}):
        failed = dismantle_network(
            network_path, [base, derived], threshold=0.1, output_store=other, input_stores=[store],
        )

    assert failed == []
    assert [key for key, _ in calls] == ["base", "derived"]
    assert calls[1][1]["base"] == [0]
    assert calls[1][1]["generator_args"]["base"] == [0]
    assert other.read()["source_run_id"].tolist() == store.read()["run_id"].tolist()


def test_a_failure_does_not_stop_the_other_methods(network_path, store):
    calls = []
    broken = make_method("broken", calls, error=RuntimeError("out of memory"))
    derived = make_method("derived", calls, depends_on="broken")
    working = make_method("working", calls)

    with patch.dict(dismantling_methods, {"broken": broken.method}):
        failed = dismantle_network(network_path, [broken, derived, working], threshold=0.1, output_store=store)

    assert failed == ["broken", "derived"]
    assert store.read()["method"].tolist() == ["working"]


def test_a_storage_failure_stops_everything(network_path, store):
    method = make_method("star_center", [])

    with patch.object(RunStore, "append", side_effect=OSError("No space left on device")):
        with pytest.raises(OSError, match="No space"):
            dismantle_network(network_path, [method], threshold=0.1, output_store=store)


def test_methods_do_not_share_their_arguments(network_path, store):
    calls = []
    methods = [make_method("first", calls), make_method("second", calls)]

    dismantle_network(network_path, methods, threshold=0.1, output_store=store)

    assert calls[0][1]["generator_args"] is not calls[1][1]["generator_args"]


def test_equivalent_best_runs_give_one_record():
    removals = [{"removal_num": 1, "id": 4, "prediction": 0.5, "lcc_size": 1, "slcc_size": 1}]
    runs = pd.DataFrame({
        "removals": [removals, removals], "r_auc": [3.0, 3.0], "rem_num": [1, 1], "slcc_peak_at": [1, 1],
        "lcc_size_at_peak": [1, 1], "slcc_size_at_peak": [1, 1], "prediction_time": [np.nan, np.nan],
    })

    record = make_run_record(runs, method="GDM")

    assert record["removals"] == [Removal(1, 4, 0.5, 1, 1)]
    assert record["prediction_time"] is None


def degree(network, **kwargs):
    return network.degree_property_map("total").a.astype(float)


def test_networks_with_the_same_name_are_not_mixed_up(network_path, store):
    """The external dismantler caches the networks."""
    method = DismantlingMethod(function=dismantler_wrapper(degree), short_name="Degree")
    dismantle_network(network_path, [MethodVariant(method)], threshold=0.1, output_store=store)
    Graph([(5, i) for i in range(STAR_SIZE) if i != 5], directed=False).save(str(network_path))

    assert dismantle_network(network_path, [MethodVariant(method)], threshold=0.1, output_store=store) == []

    # With the wrong network, removing node 5 would not be enough
    assert sorted(map(list, store.read(columns=["removal_ids"])["removal_ids"])) == [[0], [5]]


def test_plots_and_tables_can_read_the_results(network_path, store):
    method = DismantlingMethod(function=dismantler_wrapper(degree), short_name="Degree", dynamic=True)
    dismantle_network(network_path, [MethodVariant(method)], threshold=0.1, output_store=store)

    with patch.dict(dismantling_methods, {method.key: method}):
        [run] = read_run_frame(store.path, include_removals=True).to_dict("records")
        without_removals = read_run_frame([store.path])

    assert (run["network"], run["heuristic"], run["static"]) == ("star", "degree", False)
    assert run["removals"] == [{"removal_num": 1, "id": 0, "prediction": 9.0, "lcc_size": 1, "slcc_size": 1}]
    assert "removals" not in without_removals


def test_reading_an_empty_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No results"):
        read_run_frame(tmp_path)


def test_the_command_line_runs_the_method_and_then_the_reinsertion(network_path, store):
    result = subprocess.run(
        [sys.executable, "-m", "network_dismantling.dismantler", "-l", str(network_path.parent), "-t", "0.1",
         "-H", "degree+smallest_component:ties=index:order=degree", "-o", str(store.path)],
        capture_output=True, text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Cite Smallest Component Reinsertion" in result.stderr + result.stdout
    assert read_run_frame(store.path)["heuristic"].tolist() == [
        "degree", "degree+smallest_component:order=degree:target=threshold:ties=index",
    ]
