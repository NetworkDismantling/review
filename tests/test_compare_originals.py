"""The comparison with the code of the authors must be right when it finds a difference, too."""
import argparse
import csv
import shutil

import pytest

from network_dismantling.CI import original
from network_dismantling.CI.python_interface import CollectiveInfluence
from network_dismantling.heuristics.python_interface import degree
from network_dismantling.utils.compare_originals import find_original, first_difference, main, random_networks

pytestmark = pytest.mark.skipif(None in (shutil.which("make"), shutil.which("gcc")), reason="it must be compiled")


@pytest.fixture
def arguments(tmp_path) -> argparse.Namespace:
    return argparse.Namespace(heuristics=["CollectiveInfluence"], location=[], random=10, threshold=0.1,
                              max_num_vertices=None, timeout=None, output=tmp_path / "comparison.csv")


def read(arguments) -> list[dict[str, str]]:
    with arguments.output.open(newline="") as file:
        return list(csv.DictReader(file))


def test_same_removals_as_the_original_code(arguments):
    assert main(arguments) == {"identical": 30}
    assert {row["outcome"] for row in read(arguments)} == {"identical"}


def test_differences_are_found(arguments, monkeypatch):
    # The order is another one: the influence at another distance
    def another(generator_args, **kwargs):
        return original.collective_influence(generator_args={**generator_args, "l": 0}, **kwargs)

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", another)
    outcomes = main(arguments)

    assert outcomes["different"] > 0
    row = next(row for row in read(arguments) if row["outcome"] == "different")
    assert row["first_difference"] != ""


def test_failures_and_timeouts_are_not_successes(arguments, monkeypatch):
    def broken(**kwargs):
        raise RuntimeError

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", broken)
    assert main(arguments) == {"failed": 30}

    monkeypatch.undo()
    arguments.output = arguments.output.with_name("timeout.csv")
    arguments.timeout = 0
    assert main(arguments) == {"timeout": 30}


def test_results_are_not_overwritten(arguments):
    arguments.output.touch()

    with pytest.raises(FileExistsError):
        main(arguments)


def test_methods_without_the_original_code(arguments):
    assert find_original(CollectiveInfluence) is original.collective_influence
    assert find_original(degree) is None

    arguments.heuristics = ["degree"]
    with pytest.raises(ValueError, match="not available: degree"):
        main(arguments)


@pytest.mark.parametrize("first, second, expected", [
    ([1, 2], [1, 2], None), ([1, 2], [2, 1], 0), ([1, 2, 3], [1, 2, 4], 2), ([1, 2], [1, 2, 3], 2), ([], [1], 0),
])
def test_first_difference(first, second, expected):
    assert first_difference(first, second) == expected


def test_the_random_networks_are_always_the_same():
    first, second = [
        [(name, network.get_edges().tolist()) for name, network in random_networks(10)] for _ in range(2)
    ]

    assert first == second
