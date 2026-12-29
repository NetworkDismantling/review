"""Records of the best results: what is kept, what is rejected, and the tables that use them."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from graph_tool import Graph

from network_dismantling.best_known import best_known_values, is_better, update_records
from network_dismantling.cli import main
from network_dismantling.common.dataset_providers import load_network
from network_dismantling.common.evaluation import evaluate_removals
from network_dismantling.common.removal import Removal
from network_dismantling.common.static_dismantlers import component_sizes
from network_dismantling.common.storage.run_frame import read_candidates
from network_dismantling.common.storage.run_identity import network_hash
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.comparison import compare_methods, relative_to_best
from network_dismantling.table_output import make_table

NUM_NODES = 29
THRESHOLD = 0.2  # 6 nodes


@pytest.fixture
def path_network(tmp_path):
    """A path, whose nodes do not have the same number as their vertices."""
    network = Graph([(i, i + 1) for i in range(NUM_NODES - 1)], directed=False)
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=range(100, 100 + NUM_NODES))
    file = tmp_path / "networks" / "path.gt"
    file.parent.mkdir()
    network.save(str(file))

    return file


def make_run(file, method, vertices, **changes):
    network = load_network(file)
    others = np.setdiff1d(np.arange(NUM_NODES), vertices)
    lcc_sizes, slcc_sizes = component_sizes(network, np.concatenate([vertices, others]))
    removals = [
        Removal(i + 1, 100 + int(vertex), 0.0, int(lcc_sizes[i]), int(slcc_sizes[i]))
        for i, vertex in enumerate(vertices)
    ]

    return {
        "network": "path", "network_hash": network_hash(network), "network_size": NUM_NODES, "method": method,
        "threshold": THRESHOLD, "parameters": {}, "removals": removals, **evaluate_removals(removals),
        "provenance": {"commit": "abc"}, **changes,
    }


# They leave components of 5 nodes. In the second order, the first removals break the path more
FEWEST = [5, 11, 17, 23]
LOWEST = [11, 17, 5, 23]
# One more removal, but the area is lower than with the first order
MORE = [14, 7, 21, 3, 25]


@pytest.fixture
def stores(tmp_path):
    return RunStore(tmp_path / "runs"), RunStore(tmp_path / "records")


def outcomes(table):
    return dict(zip(table["Metric"], table["Record"]))


def test_the_best_run_for_each_metric_is_added_with_its_nodes(path_network, stores):
    results, records = stores
    runs = {"r_auc": make_run(path_network, "degree", MORE), "rem_num": make_run(path_network, "CoreHD", FEWEST)}
    results.append(runs.values())
    table, num_rejected = update_records([results.path], [path_network], records)

    assert num_rejected == 0
    assert dict(zip(table["Metric"], table["Method"])) == {"r_auc": "degree", "rem_num": "CoreHD"}
    assert dict(zip(table["Metric"], table["Value"])) == {metric: run[metric] for metric, run in runs.items()}
    stored = records.read(columns=["method", "removal_ids", "provenance"]).set_index("method")
    assert set(stored.index) == {"degree", "CoreHD"}
    assert stored.loc["CoreHD", "removal_ids"].tolist() == [105, 111, 117, 123]
    assert stored.loc["CoreHD", "provenance"] == '{"commit":"abc"}'


def test_only_better_runs_are_added_later(path_network, stores, tmp_path):
    results, records = stores
    results.append([make_run(path_network, "degree", FEWEST)])
    assert outcomes(update_records([results.path], [path_network], records)[0]) == {"r_auc": "new", "rem_num": "new"}
    assert set(outcomes(update_records([results.path], [path_network], records)[0]).values()) == {"unchanged"}

    others = RunStore(tmp_path / "others")
    others.append([make_run(path_network, "CoreHD", LOWEST)])
    table, _ = update_records([others.path], [path_network], records)
    assert outcomes(table) == {"r_auc": "improved", "rem_num": "unchanged"}
    # The old record is still there
    assert set(records.read()["method"]) == {"degree", "CoreHD"}


@pytest.mark.parametrize("reason, change", [
    ("sizes of the LCC", lambda run: {"removals": [replace(r, lcc_size=1) for r in run["removals"]]}),
    ("not in the network", lambda run: {"removals": [replace(r, node_id=r.node_id - 100) for r in run["removals"]]}),
    ("removed twice", lambda run: {"removals": [replace(r, node_id=105) for r in run["removals"]]}),
    ("more than the target", lambda run: {"removals": run["removals"][:1], "rem_num": 1, "r_auc": 0.0}),
    ("r_auc is 42", lambda run: {}),
    ("rem_num is 4", lambda run: {"r_auc": run["r_auc"], "rem_num": 2}),
])
def test_wrong_runs_are_rejected_and_the_next_one_is_used(path_network, stores, caplog, reason, change):
    results, records = stores
    good, wrong = make_run(path_network, "degree", FEWEST), make_run(path_network, "CoreHD", FEWEST)
    # It seems the best one
    results.append([good, {**wrong, "r_auc": 0.0, "rem_num": 1, **change(wrong)}])
    table, num_rejected = update_records([results.path], [path_network], records)

    assert num_rejected == 1
    assert reason in caplog.text
    assert set(table["Method"]) == {"degree"}
    assert records.read()["method"].tolist() == ["degree"]


def test_networks_are_recognised_by_their_content(path_network, stores, caplog):
    results, records = stores
    results.append([make_run(path_network, "degree", FEWEST, network="another name"),
                    make_run(path_network, "degree", FEWEST, network_hash="0" * 64)])
    table, _ = update_records([results.path], [path_network], records)

    assert set(table["Network"]) == {"path"}
    assert "results of 1 networks are ignored" in caplog.text


def test_a_run_with_the_id_of_a_worse_record_is_reported(path_network, stores, caplog, tmp_path):
    """E.g. the same model of GDM, with other weights."""
    results, records = stores
    records.append([make_run(path_network, "degree", FEWEST)])
    results.append([make_run(path_network, "degree", LOWEST)])
    table, _ = update_records([results.path], [path_network], records)

    assert "cannot be replaced" in caplog.text
    assert set(outcomes(table).values()) == {"unchanged"}
    assert len(records.read()) == 1


def test_rounding_does_not_make_a_record():
    assert not is_better(0.1 + 0.2 - 0.3 + 1, 1 + 1e-12)
    assert not is_better(1, 1)
    assert is_better(99, 100)


class TestTables:
    def test_the_record_has_100(self):
        values = pd.DataFrame({"x": [2.0, 3.0], "y": [4.0, 9.0]}, index=["a", "b"])
        best_known = pd.Series({"b": 3.0, "a": 1.0})

        assert relative_to_best(values, best=best_known[values.index]).to_numpy().tolist() == [[2, 4], [1, 3]]
        table = compare_methods(values, best_known=best_known)
        assert table["Median"].to_dict() == {"x": 150, "y": 350}
        assert table["Best"].to_dict() == {"x": 50, "y": 0}
        assert table["Rank"].to_dict() == {"x": 1, "y": 2}

    def test_the_records_of_a_group_are_averaged(self):
        names = [f"Erdos_Renyi_n1000_m3000_undirected_{i}" for i in range(2)]
        df = pd.DataFrame({"network": names, "heuristic": "GND", "r_auc": [10.0, 30.0]})
        table = make_table(df, layout="synthetic", best_known=pd.Series([5.0, 5.0], index=names))

        assert table.loc["ER (1K)", "GND"] == 400

    def test_networks_without_a_record_are_left_out(self, path_network, stores, caplog):
        results, records = stores
        worse = make_run(path_network, "degree", FEWEST)
        better = make_run(path_network, "CoreHD", LOWEST)
        results.append([better, {**worse, "network": "other", "network_hash": "0" * 64}])
        records.append([worse])
        df = read_candidates(results.path)

        assert best_known_values([records.path], df, "r_auc").to_dict() == {"path": worse["r_auc"]}
        assert "left out: other" in caplog.text
        assert "better than the records, and are below 100: path" in caplog.text
        with pytest.raises(ValueError, match="only for r_auc and rem_num"):
            best_known_values([records.path], df, "average_dmg")
        with pytest.raises(ValueError, match="no records"):
            best_known_values([records.path], df[df["network"] == "other"], "r_auc")

    def test_from_the_command_line(self, path_network, stores, capsys):
        results, records = stores
        results.append([make_run(path_network, "degree", FEWEST), make_run(path_network, "CoreHD", LOWEST)])
        main(["best", "-r", str(results.path), "-l", str(path_network.parent), "-o", str(records.path)])
        assert capsys.readouterr().out.split()[:3] == ["Network", "Nodes", "Threshold"]

        main(["table", "-r", str(results.path), "--best-known", str(records.path)])
        assert "100.0" in capsys.readouterr().out
        with pytest.raises(SystemExit):
            main(["table", "-r", str(results.path), "--best-known", str(records.path), "--descending"])
        assert "without --descending" in capsys.readouterr().err

    def test_a_rejected_run_changes_the_exit_code(self, path_network, stores):
        results, records = stores
        results.append([make_run(path_network, "degree", FEWEST, rem_num=1)])
        with pytest.raises(SystemExit) as error:
            main(["best", "-r", str(results.path), "-l", str(path_network), "-o", str(records.path)])

        assert error.value.code == 1
        assert not records.path.exists()
