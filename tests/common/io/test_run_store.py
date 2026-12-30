"""Tests for the crash-safe run store: durability, compaction and identity of the runs."""
import multiprocessing
import os
import signal
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from graph_tool import Graph

from network_dismantling.common.removal import Removal
from network_dismantling.common.storage import run_store
from network_dismantling.common.storage.run_identity import collect_provenance, make_run_id, network_hash
from network_dismantling.common.storage.run_store import (
    METRIC_COLUMNS,
    REMOVAL_COLUMNS,
    CorruptPartError,
    RunStore,
    removals_from_row,
)


def make_run(candidate=0, **fields):
    removals = [Removal(1, 7, 0.1 + candidate, 5, 2), Removal(2, 3, -1.5, 2, 2)]
    return {
        "network": "toy", "network_hash": "abc", "network_size": 10, "method": "GDM",
        "threshold": 0.1, "parameters": {"candidate": candidate}, "r_auc": 7.0, "rem_num": 2,
        "removals": removals, **fields,
    }


def append_forever(path, published, first_candidate):
    store = RunStore(path)
    candidate = first_candidate
    while True:
        store.append([make_run(candidate)])
        published.put(candidate)
        candidate += 1


def test_round_trip(tmp_path):
    store = RunStore(tmp_path / "runs")
    run = make_run(3, provenance={"commit": "x"}, seed=np.int64(0))

    [run_id] = store.append([run])

    [row] = store.read(columns=METRIC_COLUMNS + REMOVAL_COLUMNS).to_dict("records")
    assert row["run_id"] == run_id
    assert row["parameters"] == '{"candidate":3}'
    assert removals_from_row(row) == run["removals"]
    assert store.read(filter=pc.field("method") == "GND").empty


def test_missing_store_is_empty(tmp_path):
    store = RunStore(tmp_path / "missing")

    assert store.completed_run_ids() == set()
    assert store.compact() == 0
    assert not store.path.exists()


@pytest.mark.parametrize("fields, message", [
    ({"r_auc": None}, "Missing"),
    ({"typo": 1}, "Unknown"),
    ({"removals": [Removal(-1, -1, -1, -1, -1)]}, "numbered"),
])
def test_invalid_runs_are_rejected_before_writing(tmp_path, fields, message):
    store = RunStore(tmp_path)

    with pytest.raises(ValueError, match=message):
        store.append([make_run(), make_run(1, **fields)])

    assert store.read().empty


def test_killed_writer_loses_no_published_run(tmp_path):
    context = multiprocessing.get_context("spawn")
    published = context.SimpleQueue()
    process = context.Process(target=append_forever, args=(tmp_path, published, 0))
    process.start()
    candidates = [published.get() for _ in range(20)]

    os.kill(process.pid, signal.SIGKILL)
    process.join()

    stored = set(RunStore(tmp_path).read(columns=["parameters"])["parameters"])
    assert {f'{{"candidate":{candidate}}}' for candidate in candidates} <= stored


def test_interrupted_compaction_neither_loses_nor_duplicates(tmp_path, monkeypatch):
    store = RunStore(tmp_path)
    run_ids = [store.append([make_run(candidate)])[0] for candidate in range(5)]

    def crash(parts):
        if parts:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "_delete", staticmethod(crash))
        with pytest.raises(KeyboardInterrupt):
            store.compact()
    assert len(list(tmp_path.glob("*.parquet"))) == 6
    assert sorted(store.read()["run_id"]) == sorted(run_ids)

    store.compact()
    [compacted] = tmp_path.glob("*.parquet")
    assert pq.read_metadata(compacted).num_row_groups == 1
    assert sorted(store.read()["run_id"]) == sorted(run_ids)


def test_part_appended_during_a_compaction_is_kept(tmp_path, monkeypatch):
    store = RunStore(tmp_path)
    for candidate in range(3):
        store.append([make_run(candidate)])
    scan_parts = RunStore._scan_parts

    def scan_then_append(self, **kwargs):
        result = scan_parts(self, **kwargs)
        self.append([make_run(99)])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "_scan_parts", scan_then_append)
        store.compact()

    assert len(store.read()) == 4


def test_reader_never_sees_a_partial_compaction(tmp_path):
    store = RunStore(tmp_path)
    errors = []
    stop = threading.Event()
    store.append([make_run(0)])
    written = [1]

    def read():
        while not stop.is_set():
            expected = written[0]
            count = len(store.read(columns=["run_id"]))
            if count < expected:
                errors.append((expected, count))

    reader = threading.Thread(target=read)
    reader.start()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        for _ in range(3):
            store.append([make_run(written[0])])
            written[0] += 1
        store.compact()
    stop.set()
    reader.join()

    assert errors == []
    assert store.read()["run_id"].is_unique


def test_only_one_compaction_at_a_time(tmp_path):
    store = RunStore(tmp_path)
    store.append([make_run(0)])
    store.append([make_run(1)])

    with store._compaction_lock() as is_locked:
        assert is_locked
        assert store.compact() == 0

    assert store.compact() == 2


def test_compaction_leaves_large_parts_alone(tmp_path):
    store = RunStore(tmp_path)
    for candidate in range(4):
        store.append([make_run(candidate)])

    assert store.compact(target_size=1) == 0


def test_corrupt_part_is_reported_and_isolated(tmp_path):
    store = RunStore(tmp_path)
    store.append([make_run(0)])
    [damaged] = tmp_path.glob("*.parquet")
    [run_id] = store.append([make_run(1)])
    damaged.write_bytes(damaged.read_bytes()[:100])

    with pytest.raises(CorruptPartError, match=damaged.name):
        store.read()
    with pytest.raises(CorruptPartError):
        store.compact()

    assert store.completed_run_ids() == {run_id}
    assert damaged.exists()


def test_part_with_damaged_content_is_reported_and_isolated(tmp_path):
    """Its metadata are at the end of the file, and can still be read."""
    store = RunStore(tmp_path)
    store.append([make_run(0)])
    [damaged] = tmp_path.glob("*.parquet")
    [run_id] = store.append([make_run(1)])
    content = damaged.read_bytes()
    column = pq.ParquetFile(damaged).metadata.row_group(0).column(0)
    start, size = column.dictionary_page_offset, column.total_compressed_size
    damaged.write_bytes(content[:start] + b"\xff" * size + content[start + size:])

    with pytest.raises(CorruptPartError, match=damaged.name):
        store.read()

    assert store.completed_run_ids() == {run_id}
    assert store.read(skip_corrupt=True)["run_id"].tolist() == [run_id]
    with pytest.raises(CorruptPartError):
        store.compact()
    assert len(list(tmp_path.iterdir())) == 3  # The two parts and the lock


def test_a_wrong_filter_is_not_a_damaged_part(tmp_path):
    store = RunStore(tmp_path)
    store.append([make_run()])

    with pytest.raises(pa.ArrowInvalid, match="missing"):
        store.read(filter=pc.field("missing") == 1, skip_corrupt=True)


def test_failed_write_leaves_no_trace(tmp_path, monkeypatch):
    def fail(path):
        raise OSError("No space left on device")

    monkeypatch.setattr(run_store, "_sync", fail)
    with pytest.raises(OSError):
        RunStore(tmp_path).append([make_run()])

    assert list(tmp_path.iterdir()) == []


def test_run_id_depends_on_the_identity_only():
    identity = {"network_hash": "abc", "method": "CI", "threshold": 0.1}
    run_id = make_run_id(**identity, parameters={"l": 2, "x": 1})

    assert run_id == make_run_id(**identity, parameters={"x": np.int64(1), "l": 2})
    assert run_id != make_run_id(**identity, parameters={"l": 3, "x": 1})
    assert run_id != make_run_id(**identity, parameters={"l": 2, "x": 1}, reinsertion="reverse_greedy")
    assert run_id != make_run_id(**identity, parameters={"l": 2, "x": 1}, seed=0)


def test_network_hash_ignores_the_edge_order():
    network = Graph([(0, 1), (1, 2)], directed=False)
    shuffled = Graph([(2, 1), (1, 0)], directed=False)
    different = Graph([(0, 1), (0, 2)], directed=False)
    isolated = Graph([(0, 1), (1, 2)], directed=False)
    isolated.add_vertex()

    assert network_hash(network) == network_hash(shuffled)
    assert len({network_hash(graph) for graph in (network, different, isolated)}) == 3


def test_network_hash_uses_static_ids():
    network = Graph([(0, 1), (1, 2)], directed=False)
    renumbered = Graph([(2, 0), (0, 1)], directed=False)
    renumbered.vertex_properties["static_id"] = renumbered.new_vertex_property("int", vals=[1, 2, 0])

    assert network_hash(network) == network_hash(renumbered)


def test_provenance():
    provenance = collect_provenance(["numpy"])

    assert provenance["numpy"] == np.__version__
    assert "commit" in provenance


def test_compaction_waits_for_enough_parts(tmp_path):
    store = RunStore(tmp_path)
    for candidate in range(3):
        store.append([make_run(candidate)])

    assert store.compact(min_parts=4) == 0
    assert store.compact(min_parts=3) == 3
    assert len(store.read()) == 3
