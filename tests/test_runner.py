"""The runner stores every run, resumes, and passes the dependencies to the methods."""
import json
import logging
import os
import shutil
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from deadpool import ProcessError
from graph_tool import Graph
from graph_tool.generation import circular_graph
from threadpoolctl import threadpool_info

from network_dismantling import DismantlingMethod, MethodVariant, dismantling_methods
from network_dismantling.common.cli_arguments import parse_variants
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.removal import Removal
from network_dismantling.common.storage.run_frame import read_run_frame
from network_dismantling.common.storage.run_store import METRIC_COLUMNS, REMOVAL_COLUMNS, RunStore, removals_from_row
from network_dismantling.runner import Failure, _open_executor, make_run_record, run_grid, with_dependencies
from network_dismantling.utils.compare_originals import random_networks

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

    assert run_grid([network_path], [method], threshold=0.1, output_store=store) == []
    assert run_grid([network_path], [method], threshold=0.1, output_store=store) == []

    assert len(calls) == 1
    [row] = store.read(columns=METRIC_COLUMNS + REMOVAL_COLUMNS).to_dict("records")
    assert (row["network"], row["network_size"], row["method"]) == ("star", STAR_SIZE, "star_center")
    assert row["provenance"] is not None
    assert removals_from_row(row) == [Removal(1, 0, 0.5, 1, 1)]


def test_another_threshold_or_network_is_another_run(network_path, store):
    calls = []
    method = make_method("star_center", calls)
    run_grid([network_path], [method], threshold=0.1, output_store=store)

    run_grid([network_path], [method], threshold=0.2, output_store=store)
    # Same name, different content
    Graph([(0, i) for i in range(1, STAR_SIZE + 1)], directed=False).save(str(network_path))
    run_grid([network_path], [method], threshold=0.1, output_store=store)

    assert len(calls) == 3
    assert len(store.completed_run_ids()) == 3


def test_runs_of_other_stores_are_not_repeated(network_path, store, tmp_path):
    calls = []
    base = make_method("base", calls)
    run_grid([network_path], [base], threshold=0.1, output_store=store)
    other = RunStore(tmp_path / "other")
    derived = make_method("derived", calls, depends_on="base")

    with patch.dict(dismantling_methods, {"base": base.method}):
        failures = run_grid(
            [network_path], [base, derived], threshold=0.1, output_store=other, input_stores=[store],
        )

    assert failures == []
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
        failures = run_grid([network_path], [broken, derived, working], threshold=0.1, output_store=store)

    assert failures == [
        Failure("star", "broken", "RuntimeError: out of memory"),
        Failure("star", "derived", "it needs broken, which failed"),
    ]
    assert store.read()["method"].tolist() == ["working"]


def test_a_storage_failure_stops_everything(network_path, store):
    method = make_method("star_center", [])

    with patch.object(RunStore, "append", side_effect=OSError("No space left on device")):
        with pytest.raises(OSError, match="No space"):
            run_grid([network_path], [method], threshold=0.1, output_store=store)


def test_files_that_cannot_be_merged_do_not_stop_anything(network_path, store):
    """To merge them only makes reading faster."""
    run_grid([network_path], [make_method("first", [])], threshold=0.1, output_store=store)
    [damaged] = store.path.glob("*.parquet")
    damaged.write_bytes(damaged.read_bytes()[:100])

    with patch("network_dismantling.runner.MIN_PARTS_TO_COMPACT", 1):
        methods = [make_method("second", []), make_method("third", [])]
        assert run_grid([network_path], methods, threshold=0.1, output_store=store) == []

    assert len(store.completed_run_ids()) == 2


def test_methods_do_not_share_their_arguments(network_path, store):
    calls = []
    methods = [make_method("first", calls), make_method("second", calls)]

    run_grid([network_path], methods, threshold=0.1, output_store=store)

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
    """The runner caches the last network."""
    method = DismantlingMethod(function=dismantler_wrapper(degree), short_name="Degree")
    run_grid([network_path], [MethodVariant(method)], threshold=0.1, output_store=store)
    Graph([(5, i) for i in range(STAR_SIZE) if i != 5], directed=False).save(str(network_path))

    assert run_grid([network_path], [MethodVariant(method)], threshold=0.1, output_store=store) == []

    # With the wrong network, removing node 5 would not be enough
    assert sorted(map(list, store.read(columns=["removal_ids"])["removal_ids"])) == [[0], [5]]


def test_plots_and_tables_can_read_the_results(network_path, store):
    method = DismantlingMethod(function=dismantler_wrapper(degree), short_name="Degree", dynamic=True)
    run_grid([network_path], [MethodVariant(method)], threshold=0.1, output_store=store)

    with patch.dict(dismantling_methods, {method.key: method}):
        [run] = read_run_frame(store.path, include_removals=True).to_dict("records")
        without_removals = read_run_frame([store.path])

    assert (run["network"], run["heuristic"], run["static"]) == ("star", "degree", False)
    assert run["removals"] == [{"removal_num": 1, "id": 0, "prediction": 9.0, "lcc_size": 1, "slcc_size": 1}]
    assert "removals" not in without_removals


def test_reading_an_empty_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No results"):
        read_run_frame(tmp_path)


class TestManyJobs:
    """The runs are made by other processes, that find the methods by name."""

    METHODS = ["degree", "random:seed=0,1", "CollectiveInfluence:l=1+smallest_component:order=degree"]

    @pytest.fixture
    def network_paths(self, tmp_path):
        paths = []
        for name, network in random_networks(5):
            paths.append(tmp_path / f"{name}.gt")
            network.save(str(paths[-1]))

        return paths

    def test_the_results_are_the_same(self, network_paths, tmp_path):
        variants = with_dependencies(parse_variants(self.METHODS))
        runs = []
        for jobs in (1, 3):
            store = RunStore(tmp_path / f"runs_{jobs}")
            assert run_grid(network_paths, variants, 0.1, store, jobs=jobs) == []
            runs.append(store.read().sort_values("run_id", ignore_index=True))

        serial, parallel = runs
        assert len(serial) == 5 * 6
        changing = ["prediction_time", "dismantle_time", "provenance"]
        pd.testing.assert_frame_equal(serial.drop(columns=changing), parallel.drop(columns=changing))
        assert {json.loads(text)["jobs"] for text in parallel["provenance"]} == {3}

    def test_a_run_that_takes_too_long_is_stopped(self, tmp_path):
        path = tmp_path / "ring.gt"
        circular_graph(3000).save(str(path))
        store = RunStore(tmp_path / "runs")
        slow = "EGND:runs=1000000"  # Minutes
        variants = with_dependencies(parse_variants([f"{slow}+smallest_component:order=degree", "degree"]))

        failures = run_grid([path], variants, 0.1, store, jobs=2, timeout=5)

        assert [failure.reason for failure in failures][0] == "time limit reached"
        assert ["it needs" in failure.reason for failure in failures] == [False, True, True]
        assert store.read()["method"].tolist() == ["degree"]

    def test_a_process_that_crashes_does_not_stop_the_others(self):
        with _open_executor(jobs=2, timeout=None) as executor:
            crashed = [executor.submit(os._exit, 1) for _ in range(3)]
            others = [executor.submit(abs, -i) for i in range(5)]

            assert all(isinstance(future.exception(), ProcessError) for future in crashed)
            assert [future.result() for future in others] == list(range(5))

    def test_the_messages_of_the_processes_are_shown(self, caplog):
        with _open_executor(jobs=2, timeout=None) as executor:
            executor.submit(logging.getLogger("network_dismantling.a_method").warning, "From a process").result()

        assert ("network_dismantling.a_method", logging.WARNING, "From a process") in caplog.record_tuples


def test_a_run_uses_one_thread_unless_more_are_requested(network_path, store):
    limits = []

    def function(network, num_threads, **kwargs):
        limits.append((num_threads, {pool["num_threads"] for pool in threadpool_info()}))
        return degree(network)

    variant = MethodVariant(DismantlingMethod(function=dismantler_wrapper(function), short_name="Threads"))
    run_grid([network_path], [variant], 0.1, store)
    run_grid([network_path], [variant], 0.2, store, num_threads=2)

    assert limits == [(1, {1}), (2, {2})]
    assert [json.loads(text)["threads"] for text in store.read()["provenance"]] == [1, 2]


def test_the_same_network_is_dismantled_once(network_path, store):
    calls = []
    copy = shutil.copy(network_path, network_path.with_stem("copy"))

    assert run_grid([network_path, copy], [make_method("star_center", calls)], 0.1, store) == []
    assert len(calls) == 1


def test_large_networks_can_be_skipped(network_path, store):
    calls = []
    method = make_method("star_center", calls)

    assert run_grid([network_path], [method], 0.1, store, max_nodes=STAR_SIZE - 1) == []
    assert calls == []
    run_grid([network_path], [method], 0.1, store, max_nodes=STAR_SIZE)
    assert len(calls) == 1


def test_a_broken_file_does_not_stop_the_other_networks(network_path, store):
    broken = network_path.with_name("broken.gt")
    broken.write_text("not a network")

    [failure] = run_grid([broken, network_path], [make_method("star_center", [])], 0.1, store)

    assert (failure.network, failure.variant) == ("broken", None)
    assert store.read()["network"].tolist() == ["star"]
