"""Import of the results of the previous versions."""
import json

import numpy as np
import pandas as pd
import pytest
from graph_tool.generation import lattice, random_graph

from network_dismantling.common.reinsertion import num_neighbors
from network_dismantling.common.static_dismantlers import component_sizes
from network_dismantling.common.storage.run_frame import read_run_frame
from network_dismantling.common.storage.run_store import RunStore, removals_from_row
from network_dismantling.GDM.model_files import ModelConfig
from network_dismantling.utils.import_results import Importer, RejectedRun, parse_removals

THRESHOLD = 0.1
MODEL_COLUMNS = {
    "features": "chi_degree,clustering_coefficient,degree,kcore", "conv_layers": "40,30,", "heads": "5,5,",
    "fc_layers": "100,100,1,", "model_seed": 0, "num_epochs": 50, "learning_rate": 0.003, "weight_decay": 1e-5,
    "seed": np.nan,
}


@pytest.fixture(scope="module")
def network():
    np.random.seed(0)
    return random_graph(60, lambda: np.random.poisson(3) + 1, directed=False)


@pytest.fixture
def folder(tmp_path, network):
    (tmp_path / "networks").mkdir()
    network.save(str(tmp_path / "networks" / "net.gt"))

    return tmp_path


def dismantle(network, order, scores=None, extra=0):
    """Return the removals as the previous versions wrote them, with the sizes as fractions."""
    order = np.asarray(order)
    num_nodes = network.num_vertices()
    left = np.setdiff1d(np.arange(num_nodes), order)
    lcc_sizes, slcc_sizes = component_sizes(network, np.concatenate([order, left]))
    num_removals = int(np.argmax(lcc_sizes <= np.ceil(num_nodes * THRESHOLD))) + 1 + extra
    scores = np.arange(len(order), 0, -1) if scores is None else scores

    return [
        (i + 1, int(order[i]), float(scores[i]), float(lcc_sizes[i] / num_nodes), float(slcc_sizes[i] / num_nodes))
        for i in range(num_removals)
    ]


def by_degree(network, vertices=None):
    vertices = np.arange(network.num_vertices()) if vertices is None else np.sort(vertices)

    return vertices[np.argsort(-num_neighbors(network)[vertices], kind="stable")]


def write(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"network": "net", **row} for row in rows]).to_csv(path, index=False)

    return path


def import_files(folder, *paths, threshold=THRESHOLD):
    importer = Importer((folder / "networks").rglob("*.gt"), RunStore(folder / "runs"), threshold)
    importer.import_files(paths)

    return importer.counts


def stored(folder):
    names = ["run_id", "method", "parameters", "reinsertion", "threshold", "source_run_id", "provenance", "rem_num",
             "r_auc", "removal_ids", "removal_predictions", "removal_lcc_sizes", "removal_slcc_sizes"]

    return RunStore(folder / "runs").read(columns=names)


@pytest.mark.parametrize("value", [
    "[(1, 4, 0.5, 0.9, 0.1), (2, 7, 0.25, 0.8, 0.1)]",
    "[(np.int64(1), np.int64(4), np.float64(0.5), 0.9, 0.1), (2, 7, np.float64(0.25), 0.8, 0.1)]",
    [{"removal_num": 1, "id": 4, "prediction": 0.5, "lcc_size": 0.9, "slcc_size": 0.1},
     {"removal_num": 2, "id": 7, "prediction": 0.25, "lcc_size": 0.8, "slcc_size": 0.1}],
])
def test_all_the_layouts_of_the_removals_are_read(value):
    np.testing.assert_array_equal(parse_removals(value), [[1, 4, 0.5, 0.9, 0.1], [2, 7, 0.25, 0.8, 0.1]])


@pytest.mark.parametrize("value", ["[]", "", None, float("nan"), "[(1, 4, 0.5)]"])
def test_missing_removals_are_rejected(value):
    with pytest.raises(RejectedRun):
        parse_removals(value)


def test_the_run_is_the_same_that_would_be_made_today(folder, network):
    removals = dismantle(network, by_degree(network))
    path = write(folder / "old.csv", {"heuristic": "degree", "static": True, "removals": removals})

    assert import_files(folder, path) == {"imported": 1}

    [row] = stored(folder).to_dict("records")
    assert (row["method"], row["parameters"], row["threshold"]) == ("degree", "{}", THRESHOLD)
    assert json.loads(row["provenance"]) == {"imported_from": "old.csv"}
    # Sizes are stored as numbers of nodes
    expected = [(num, node, score, round(lcc * 60), round(slcc * 60)) for num, node, score, lcc, slcc in removals]
    assert [removal.to_tuple() for removal in removals_from_row(row)] == expected
    assert read_run_frame(folder / "runs")["heuristic"].tolist() == ["degree"]


def test_parquet_files_with_the_number_of_nodes_are_read(folder, network):
    names = ("removal_num", "id", "prediction", "lcc_size", "slcc_size")
    removals = [
        dict(zip(names, (num, node, score, round(lcc * 60), round(slcc * 60))))
        for num, node, score, lcc, slcc in dismantle(network, by_degree(network))
    ]
    path = folder / "old.parquet"
    pd.DataFrame([{"network": "net", "heuristic": "degree", "threshold": 0.1, "removals": removals}]).to_parquet(path)

    assert import_files(folder, path, threshold=None) == {"imported": 1}


def test_importing_twice_adds_nothing(folder, network):
    path = write(folder / "old.csv", {"heuristic": "GND", "removals": dismantle(network, by_degree(network))})
    import_files(folder, path)

    assert import_files(folder, path) == {"already stored": 1}
    assert len(stored(folder)) == 1


def test_old_names_and_scores_computed_again(folder, network):
    removals = dismantle(network, by_degree(network))
    path = write(
        folder / "old.csv",
        {"heuristic": "collective_influence_ell2", "static": False, "removals": removals},
        {"heuristic": "degree", "static": False, "removals": removals},
        {"heuristic": "EI_s1", "static": np.nan, "removals": removals},
    )
    import_files(folder, path)

    runs = stored(folder)
    assert dict(zip(runs["method"], runs["parameters"])) == {
        "CollectiveInfluence": '{"l":2}',
        "degree_dynamic": "{}",
        # Its seed is not known
        "ExplosiveImmunization": '{"candidates":1000,"sigma":1}',
    }
    assert set(read_run_frame(folder / "runs")["heuristic"]) == {
        "CollectiveInfluenceL2", "degree_dynamic", "ExplosiveImmunization:candidates=1000:sigma=1",
    }


def test_removals_after_the_target_are_dropped(folder, network):
    removals = dismantle(network, by_degree(network), extra=2)
    path = write(folder / "old.csv", {"heuristic": "CoreHD", "removals": removals})

    assert import_files(folder, path)["cut at the target"] == 1

    [row] = stored(folder).to_dict("records")
    assert row["rem_num"] == len(removals) - 2
    assert json.loads(row["provenance"])["removals_after_target"] == 2


def test_wrong_runs_are_rejected_and_the_others_are_imported(folder, network):
    removals = dismantle(network, by_degree(network))
    num, node, score, lcc, slcc = removals[3]
    wrong_size = [*removals[:3], (num, node, score, lcc - 0.1, slcc), *removals[4:]]
    unknown_node = [(1, 999, 1.0, 1.0, 0.0), *removals[1:]]
    repeated_node = [*removals[:3], removals[2], *removals[4:]]
    path = write(
        folder / "old.csv",
        {"heuristic": "MS", "removals": wrong_size},
        {"heuristic": "MS", "removals": unknown_node},
        {"heuristic": "MS", "removals": repeated_node},
        {"heuristic": "MS", "removals": removals[:-1]},
        {"heuristic": "MS", "removals": None},
        {"heuristic": "unheard_of", "removals": removals},
        {"heuristic": "MS", "network": "missing", "removals": removals},
        {"heuristic": "MS", "removals": removals},
    )

    assert import_files(folder, path) == {"rejected": 7, "imported": 1}


def test_a_run_without_a_threshold_is_rejected(folder, network):
    path = write(folder / "old.csv", {"heuristic": "MS", "removals": dismantle(network, by_degree(network))})

    assert import_files(folder, path, threshold=None) == {"rejected": 1}


def test_the_network_is_the_one_that_agrees_with_the_removals(folder, network):
    (folder / "networks" / "another").mkdir()
    lattice([6, 10]).save(str(folder / "networks" / "another" / "net.gt"))
    path = write(folder / "old.csv", {"heuristic": "MS", "removals": dismantle(network, by_degree(network))})

    assert import_files(folder, path) == {"imported": 1}


@pytest.mark.parametrize("order", ["original", "degree"])
def test_the_order_after_a_reinsertion_is_recognised(folder, network, order):
    removals = dismantle(network, np.random.default_rng(0).permutation(60))
    source = [removal[1] for removal in removals]
    # Nothing is put back, thus only the order changes
    after = dismantle(network, source if order == "original" else by_degree(network, source))
    # The file with the reinsertion comes first
    rows = {"heuristic": "GNDR", "removals": after}, {"heuristic": "GND", "removals": removals}
    path = write(folder / "old.csv", *rows)

    assert import_files(folder, path)["imported"] == 2

    # With the seed of the old engine, and not that of the current one
    assert set(stored(folder)["parameters"]) == {'{"seed":1}'}
    runs = stored(folder).set_index("reinsertion")
    key = f"smallest_component:order={order}:target=threshold:ties=index"
    assert runs.loc[key, "source_run_id"] == runs.loc[runs.index.isna(), "run_id"].item()


def test_the_run_before_a_reinsertion_is_not_that_of_another_run(folder, network):
    """GND is random: the two methods could be run on different removals."""
    path = write(
        folder / "old.csv",
        {"heuristic": "GND", "removals": dismantle(network, by_degree(network))},
        {"heuristic": "GNDR", "removals": dismantle(network, by_degree(network)[::-1])},
    )

    assert import_files(folder, path)["imported"] == 2
    assert stored(folder)["source_run_id"].isna().all()


@pytest.mark.parametrize("prefix, method, no_reinsertion", [
    ("GAT_Model_LCC_ONLY", "GDM", "missing"), ("GAT_Model_CORE_LCC_ONLY", "CoreGDM", "none"),
])
def test_grids_of_the_models(folder, network, prefix, method, no_reinsertion):
    removals = dismantle(network, np.random.default_rng(0).permutation(60))
    files = folder / "T_0.1"
    paths = [
        write(files / f"{prefix}_net{suffix}.csv", {**MODEL_COLUMNS, "removals": removals})
        for suffix in ("_reinserted", "")
    ]

    assert import_files(folder, *paths, threshold=None)["imported"] == 2

    key = "smallest_component:order=original:target=reached:ties=index"
    runs = stored(folder).fillna({"reinsertion": "missing"}).set_index("reinsertion")
    assert set(runs.index) == {no_reinsertion, key}
    assert set(runs["method"]) == {method}
    assert [json.loads(parameters) for parameters in runs["parameters"]] == [
        ModelConfig(conv_layers=(40, 30), heads=(5, 5), fc_layers=(100, 100)).parameters
    ] * 2
    assert runs.loc[key, "source_run_id"] == runs.loc[runs.index != key, "run_id"].item()


def test_best_runs_whose_model_was_not_saved(folder, network):
    removals = dismantle(network, by_degree(network))
    path = write(folder / "old.csv", {"heuristic": "GDM", "removals": removals})
    import_files(folder, path)

    assert stored(folder)["parameters"].tolist() == ["{}"]
    assert read_run_frame(folder / "runs")["heuristic"].tolist() == ["GDM"]


def test_files_without_runs_are_ignored(folder):
    (folder / "empty.csv").write_text("")
    times = write(folder / "times.csv", {"heuristic": "GND", "dismantle_time": 1.0})

    assert import_files(folder, folder / "empty.csv", times) == {}
