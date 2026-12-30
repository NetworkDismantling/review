"""The commands of ndbench: what they check, what they write and when they fail."""
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from graph_tool import Graph, load_graph
from graph_tool.generation import circular_graph, price_network
from matplotlib.axes import Axes

from network_dismantling.cli import COMMANDS, main
from network_dismantling.common.removal import Removal
from network_dismantling.common.storage.run_frame import read_run_frame
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.plot import best_runs, select_runs
from network_dismantling.plot_theme import PALETTES
from network_dismantling.registry import dismantling_methods, reinsertion_methods
from network_dismantling.table_output import make_table

ROOT = Path(__file__).parent.parent


@pytest.fixture
def networks(tmp_path):
    folder = tmp_path / "networks"
    folder.mkdir()
    Graph([(0, i) for i in range(1, 10)], directed=False).save(str(folder / "star.gt"))
    Graph([(i, i + 1) for i in range(19)], directed=False).save(str(folder / "path.gt"))

    return folder


@pytest.fixture
def results(tmp_path):
    return tmp_path / "runs"


def run(networks, results, *arguments):
    main(["run", "--location", str(networks), "--output", str(results), *arguments])


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_a_help(command, capsys):
    with pytest.raises(SystemExit) as error:
        main([command, "--help"])

    assert error.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: ndbench {command} ")


def test_the_program_can_be_called_from_the_shell(networks, results):
    result = subprocess.run(
        [sys.executable, "-m", "network_dismantling", "run", "-l", str(networks), "-o", str(results), "--jobs", "2",
         "-m", "degree+smallest_component:ties=index:order=degree"],
        capture_output=True, text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Cite Smallest Component Reinsertion" in result.stderr
    assert sorted(read_run_frame(results)["heuristic"]) == [
        "degree", "degree", *["degree+smallest_component:order=degree:ties=index"] * 2,
    ]


class TestRun:
    def test_the_networks_can_be_filtered(self, networks, results):
        run(networks, results, "-m", "degree", "--filter", "st*", "--threshold", "0.3")

        [stored] = RunStore(results).read().to_dict("records")
        assert (stored["network"], stored["threshold"]) == ("star", 0.3)

    def test_a_dry_run_does_nothing(self, networks, results, capsys):
        run(networks, results, "-m", "degree", "--filter", "star")
        capsys.readouterr()
        run(networks, results, "-m", "degree", "random:seed=3", "--dry-run")

        assert capsys.readouterr().out.splitlines() == [
            "to run\tpath\tdegree", "to run\tpath\trandom:seed=3",
            "stored\tstar\tdegree", "to run\tstar\trandom:seed=3",
        ]
        assert len(RunStore(results).completed_run_ids()) == 1

    def test_runs_of_other_directories_are_not_repeated(self, networks, results):
        run(networks, results, "-m", "degree")
        other = results.with_name("other")
        run(networks, other, "-m", "degree", "random", "--input", str(results))

        assert RunStore(other).read()["method"].tolist() == ["random", "random"]

    def test_failures_change_the_exit_status(self, networks, results):
        (networks / "broken.gt").write_text("not a network")

        with pytest.raises(SystemExit, match="1"):
            run(networks, results, "-m", "degree")
        assert len(RunStore(results).completed_run_ids()) == 2

    @pytest.mark.parametrize("arguments, message", [
        (["-m", "degre"], "'degre' is not one of the available methods"),
        (["-m", "random:seed=-1"], "-1 is less than 0"),
        (["-m", "degree", "-t", "1"], "1 is not between 0 and 1"),
        (["-m", "degree", "-j", "0"], "0 is not positive"),
        (["-m", "degree", "-F", "missing"], "No networks in"),
        (["-m", "degree", "-i", "missing"], "does not exist"),
        (["-m", "degree", "-o", "results.csv"], "ndbench import"),
        (["-m", "degree", "--thresh", "0.2"], "unrecognized arguments"),
    ])
    def test_wrong_arguments_are_refused_before_starting(self, networks, results, capsys, arguments, message):
        with pytest.raises(SystemExit) as error:
            run(networks, results, *arguments)

        assert error.value.code == 2
        assert message in capsys.readouterr().err
        assert not results.exists()

    def test_a_dry_run_continues_after_a_broken_file(self, networks, results, capsys):
        (networks / "broken.gt").write_text("not a network")

        with pytest.raises(SystemExit, match="1"):
            run(networks, results, "-m", "degree", "--dry-run")
        assert capsys.readouterr().out.splitlines() == ["to run\tpath\tdegree", "to run\tstar\tdegree"]

    def test_the_output_is_checked_before_starting(self, networks, tmp_path):
        (tmp_path / "file").touch()  # Nothing can be created in it, even by the administrator

        with patch("network_dismantling.dismantler.run_grid") as run_grid, pytest.raises(SystemExit, match="1"):
            run(networks, tmp_path / "file" / "runs", "-m", "degree")
        run_grid.assert_not_called()

    @staticmethod
    def start(networks, results, *arguments):
        """Start the command as from a shell, in a session of its own."""
        return subprocess.Popen(
            [sys.executable, "-m", "network_dismantling", "run", "-l", str(networks), "-o", str(results), *arguments],
            stderr=subprocess.PIPE, text=True, start_new_session=True,
        )

    @pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGHUP, signal.SIGKILL])
    def test_interrupted_runs_leave_no_processes_behind(self, networks, results, stop):
        circular_graph(3000).save(str(networks / "ring.gt"))
        # Minutes, while the other one is immediate
        process = self.start(networks, results, "-F", "ring", "-j", "2", "-m", "EGND:runs=1000000", "degree")
        while not RunStore(results).completed_run_ids():
            assert process.poll() is None
            time.sleep(0.1)
        process.send_signal(stop)

        # The other processes have the same standard error: if one were alive, this would wait for it
        messages = process.communicate(timeout=30)[1]
        if stop != signal.SIGKILL:  # It cannot be handled
            assert "Interrupted" in messages
            assert process.returncode == 130

    def test_a_compiled_function_can_be_interrupted(self, networks, results):
        price_network(100_000, m=8, directed=False).save(str(networks / "large.gt"))
        # Minutes, in only one call
        process = self.start(networks, results, "-F", "large", "-m", "CollectiveInfluence:l=3")
        for line in process.stderr:
            if "large: started" in line:
                break
        time.sleep(5)
        process.send_signal(signal.SIGINT)

        try:
            assert "Interrupted" in process.communicate(timeout=20)[1]
            assert process.returncode == 130
        finally:
            process.kill()


class TestMethods:
    def test_the_list_has_the_parameters_and_their_limits(self, capsys):
        main(["methods"])
        text = capsys.readouterr().out

        assert "l = 1, 2, 3  (int from 0)" in text
        assert "smallest_component  -  Smallest Component Reinsertion" in text

    def test_a_method_is_described_with_its_name_or_that_of_a_variant(self, capsys):
        main(["methods", "GND"])
        by_key = capsys.readouterr().out
        main(["methods", "GNDR"])

        assert capsys.readouterr().out == by_key
        assert "GNDR = GND:seed=5489+smallest_component" in by_key
        assert "Cite as:\nRen, X.-L." in by_key

    def test_only_a_method_with_a_paper_says_how_to_cite_it(self, capsys):
        main(["methods", "pagerank_dynamic"])
        assert "10.1016/S0169-7552(98)00110-X\nHolme" in capsys.readouterr().out

        main(["methods", "exact_search"])
        assert "Cite as" not in capsys.readouterr().out

    def test_the_papers_of_the_methods_are_in_the_list_of_citations(self):
        listed = set(re.findall(r"^DOI:? \[(.+?)\]", (ROOT / "CITATIONS.md").read_text(), re.MULTILINE))
        cited = {
            key: re.findall(r"https://doi\.org/(\S+)", method.citation)
            for key, method in {**dismantling_methods, **reinsertion_methods}.items()
        }

        assert {key for key, papers in cited.items() if not papers} == {"exact_search"}  # It has no paper
        assert {paper for papers in cited.values() for paper in papers} <= listed


class TestTable:
    COLUMNS = ["network", "heuristic", "r_auc", "rem_num"]

    @staticmethod
    def frame(*rows):
        return pd.DataFrame(rows, columns=TestTable.COLUMNS)

    def test_the_best_method_has_100(self):
        table = make_table(self.frame(
            ("a", "GNDR", 5.0, 1), ("a", "GND", 10.0, 1), ("a", "MS", 20.0, 1),
            ("b", "GNDR", 30.0, 1), ("b", "GND", 20.0, 1), ("b", "MS", 10.0, 1),
        ))

        # Those with a reinsertion are the last, even if they are better
        assert table.columns.tolist() == ["GND", "MS", "GND +R"]
        assert table.loc["a"].tolist() == [200, 400, 100]
        assert table.loc["b"].tolist() == [200, 100, 300]
        assert table.loc["Average"].tolist() == [200, 250, 200]

    def test_missing_results(self):
        df = self.frame(("a", "GND", 1.0, 1), ("a", "CoreHD", 2.0, 1), ("b", "GND", 1.0, 1))

        assert np.isnan(make_table(df).loc["b", "CoreHD"])
        assert make_table(df, drop_incomplete="networks").index.tolist() == ["a", "Average"]
        assert make_table(df, drop_incomplete="methods").columns.tolist() == ["GND"]
        with pytest.raises(ValueError, match="No network"):
            make_table(df.iloc[1:], drop_incomplete="networks")

    def test_instances_of_a_model_are_averaged(self):
        name = "Erdos_Renyi_n1000_m3000_undirected_{}"
        table = make_table(self.frame(
            (name.format(0), "GND", 1.0, 1), (name.format(1), "GND", 3.0, 1),
            (name.format(0), "CoreHD", 4.0, 1), (name.format(1), "CoreHD", 4.0, 1),
        ), layout="synthetic")

        assert table.to_dict("index") == {
            "ER (1K)": {"GND": 100, "CoreHD": 200}, "Average": {"GND": 100, "CoreHD": 200},
        }

    def test_the_parameters_of_the_lfr_model_are_columns(self):
        name = "LFRp1_N16384_k6.0_maxk128_mu0.1_t12.2_t21.0_minc128_maxc640_S0_i10"
        table = make_table(self.frame((name, "GND", 1.0, 1)), layout="lfr")

        assert table.index[0] == ("LFR p1 (16.4K)", 16384, 6.0, 128, 0.1, 2.2, 1.0, 128, 640)
        with pytest.raises(ValueError, match="does not describe"):
            make_table(self.frame(("star", "GND", 1.0, 1)), layout="lfr")

    def test_the_files_are_written(self, networks, results, tmp_path, capsys):
        run(networks, results, "-m", "degree", "random")
        main(["table", "--results", str(results), "--metric", "rem_num", "--output", str(tmp_path / "tables")])

        files = {path.name for path in (tmp_path / "tables").iterdir()}
        assert files == {"networks_rem_num.csv", "networks_rem_num.tex"}
        assert "Average" in capsys.readouterr().out

    def test_statistics(self, networks, results, tmp_path, capsys):
        run(networks, results, "-m", "degree", "random")
        arguments = ["table", "--results", str(results), "--statistics", "--output", str(tmp_path / "tables")]
        capsys.readouterr()
        main(arguments)

        assert capsys.readouterr().out.split()[:4] == ["Rank", "Low", "High", "Groups"]
        assert {path.name for path in (tmp_path / "tables").iterdir()} == {
            "statistics_r_auc.csv", "statistics_r_auc.tex",
        }
        with pytest.raises(SystemExit):
            main([*arguments, "--pivot"])
        assert "own layout" in capsys.readouterr().err

    def test_a_grid_is_read_on_what_is_compared_or_with_fixed_parameters(self, results, capsys):
        # On each network, the model with the lowest AUC needs more removals
        sizes = {("star", "1"): [5, 1, 1], ("star", "5"): [9, 2], ("path", "1"): [6, 1, 1, 1], ("path", "5"): [9, 1]}
        parameters = {"conv_layers": "5", "fc_layers": "100", "features": "f", "seed": 0, "learning_rate": 0.1,
                      "weight_decay": 0.1, "num_epochs": 1}
        RunStore(results).append([{
            "network": network, "network_hash": network, "network_size": 10, "method": method, "threshold": 0.2,
            "parameters": {**parameters, "heads": heads} if method == "GDM" else {},
            "removals": [Removal(i, i, 0.0, size, 0) for i, size in enumerate(lcc_sizes, start=1)],
            "r_auc": float(sum(lcc_sizes)), "rem_num": len(lcc_sizes),
            "slcc_peak_at": 1, "lcc_size_at_peak": 1, "slcc_size_at_peak": 1,
        } for (network, heads), lcc_sizes in sizes.items() for method in ("GDM", "degree")
            if method == "GDM" or heads == "1"])
        table = ["table", "--results", str(results), "--metric"]

        main([*table, "rem_num"])
        assert capsys.readouterr().out.splitlines()[-1].split() == ["Average", "100.0", "175.0"]
        main([*table, "r_auc"])
        assert capsys.readouterr().out.splitlines()[-1].split() == ["Average", "100.0", "100.0"]
        main([*table, "rem_num", "--statistics"])
        assert "Fixed" in capsys.readouterr().out
        main([*table, "rem_num", "--statistics", "--fixed-parameters"])
        assert "Fixed" not in capsys.readouterr().out


class TestPlot:
    def test_a_figure_for_each_network(self, networks, results, tmp_path):
        run(networks, results, "-m", "degree", "random")
        main(["plot", "--results", str(results), "--output", str(tmp_path / "figures")])

        assert {path.name for path in (tmp_path / "figures").iterdir()} == {"star.pdf", "path.pdf"}

    def test_the_palette_can_be_chosen(self, networks, results, tmp_path):
        run(networks, results, "-m", "degree")
        with patch.object(Axes, "plot", autospec=True, side_effect=Axes.plot) as plot:
            main(["plot", "--results", str(results), "--output", str(tmp_path), "--palette", "dark"])

        assert {call.kwargs["color"] for call in plot.call_args_list} == {PALETTES["dark"].colors["black"]}

    def test_the_names_are_next_to_the_curves_if_they_are_few(self, networks, results, tmp_path):
        run(networks, results, "-m", "degree", "random")
        with patch.object(Axes, "annotate", autospec=True, side_effect=Axes.annotate) as annotate:
            main(["plot", "--results", str(results), "--output", str(tmp_path)])
            assert {call.args[1] for call in annotate.call_args_list} == {"Degree", "Rnd"}

            annotate.reset_mock()
            with patch("network_dismantling.plot.MAX_LABELED_CURVES", 1):
                main(["plot", "--results", str(results), "--output", str(tmp_path)])
            annotate.assert_not_called()

    def test_queries(self, networks, results, capsys):
        run(networks, results, "-m", "degree", "random")
        df = read_run_frame(results)

        assert set(select_runs(df, "network == 'star' and average_dmg > 0")["network"]) == {"star"}
        with pytest.raises(ValueError, match="No results"):
            select_runs(df, "network in @review_networks")
        with pytest.raises(ValueError, match="not valid"):
            select_runs(df, "missing == 1")

    def test_results_with_different_thresholds_are_not_compared(self, networks, results):
        for threshold in ("0.1", "0.2"):
            run(networks, results, "-m", "degree", "-t", threshold)

        with pytest.raises(ValueError, match="threshold"):
            select_runs(read_run_frame(results), None)

    def test_results_on_different_versions_of_a_network_are_not_compared(self, networks, results):
        run(networks, results, "-m", "degree")
        network = load_graph(str(networks / "star.gt"))
        network.remove_edge(next(network.edges()))
        network.save(str(networks / "star.gt"))
        run(networks, results, "-m", "degree")
        df = read_run_frame(results)

        with pytest.raises(ValueError, match="star.*network_hash != "):
            select_runs(df, None)
        old_hash = df.loc[df["network"] == "star", "network_hash"].iloc[0]
        assert not select_runs(df, f"network_hash != '{old_hash}'").empty

    def test_the_best_runs_are_the_first(self):
        df = pd.DataFrame({"network": "a", "heuristic": ["x", "y", "y"], "r_auc": [2, 3, 1], "rem_num": 1})

        assert best_runs(df, "r_auc")["r_auc"].tolist() == [1, 2]
        assert best_runs(df, "r_auc", descending=True)["r_auc"].tolist() == [3, 2]


class TestConvert:
    @pytest.mark.parametrize("extension, content", [
        ("edgelist", "5 6\n6 7\n7 5\n7 8\n"), ("net", "*vertices 4\n1 a\n2 b\n3 c\n4 d\n*edges\n1 2\n2 3\n3 1\n3 4\n"),
    ])
    def test_to_graph_tool(self, tmp_path, extension, content):
        (tmp_path / f"network.v1.{extension}").write_text(content)
        main(["convert", str(tmp_path), "--output", str(tmp_path / "output")])

        network = load_graph(str(tmp_path / "output" / "network.v1.gt"))
        assert (network.num_vertices(), network.num_edges(), network.is_directed()) == (4, 4, False)

    def test_files_are_not_replaced(self, tmp_path):
        (tmp_path / "network.edgelist").write_text("0 1\n")
        (tmp_path / "network.gt").write_text("precious")

        with pytest.raises(SystemExit, match="1"):
            main(["convert", str(tmp_path / "network.edgelist")])
        assert (tmp_path / "network.gt").read_text() == "precious"


def test_results_of_the_previous_versions_can_be_imported(networks, results, tmp_path):
    removals = [(1, 0, 9.0, 0.1, 0.1)]
    pd.DataFrame([{"network": "star", "heuristic": "degree", "removals": json.dumps(removals)}]).to_csv(
        tmp_path / "old.csv", index=False,
    )
    main(["import", str(tmp_path / "old.csv"), "--location", str(networks), "--output", str(results),
          "--threshold", "0.1"])

    assert read_run_frame(results)["heuristic"].tolist() == ["degree"]
