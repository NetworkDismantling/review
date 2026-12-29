"""The comparison with the code of the authors must be right when it finds a difference, too."""
import csv
import shutil
from functools import partial
from pathlib import Path
from subprocess import TimeoutExpired

import pandas as pd
import pytest

from network_dismantling.CI import original
from network_dismantling.CI.python_interface import CollectiveInfluence
from network_dismantling.heuristics.python_interface import degree
from network_dismantling.registry import select_variants
from network_dismantling.utils.compare_originals import (
    compare_grid,
    find_original,
    first_difference,
    main,
    random_networks,
    summarize,
)

pytestmark = pytest.mark.skipif(None in (shutil.which("make"), shutil.which("gcc")), reason="it must be compiled")


@pytest.fixture
def output(tmp_path) -> Path:
    return tmp_path / "comparison.csv"


@pytest.fixture
def compare(output):
    """Three variants on ten networks."""
    return partial(compare_grid, select_variants("CollectiveInfluence"), random_networks(10), threshold=0.1,
                   output=output)


def read(output: Path) -> list[dict[str, str]]:
    with output.open(newline="") as file:
        return list(csv.DictReader(file))


def test_same_removals_as_the_original_code(compare, output):
    assert compare() == {"identical": 30}
    assert {row["outcome"] for row in read(output)} == {"identical"}


def test_differences_are_found(compare, output, monkeypatch):
    # The order is another one: the influence at another distance
    def another(generator_args, **kwargs):
        return original.collective_influence(generator_args={**generator_args, "l": 0}, **kwargs)

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", another)
    outcomes = compare()

    assert outcomes["different"] > 0
    row = next(row for row in read(output) if row["outcome"] == "different")
    assert row["first_difference"] != ""


def test_differences_from_an_approximate_program(compare, output, monkeypatch, caplog):
    def another(generator_args, **kwargs):
        return original.collective_influence(generator_args={**generator_args, "l": 0}, **kwargs)

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", another)
    monkeypatch.setattr(original, "APPROXIMATE", {"CollectiveInfluence": "it stops early"}, raising=False)
    outcomes = compare()

    assert outcomes["approximate"] > 0
    assert set(outcomes) <= {"approximate", "identical"}
    assert "it stops early" in caplog.text


def test_failures_are_not_successes(compare, monkeypatch):
    def broken(**kwargs):
        raise RuntimeError

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", broken)
    assert compare() == {"failed": 30}


def test_timeouts_are_not_successes(compare, monkeypatch):
    # Not the program of the authors with a very short limit: sometimes it ends before the time is checked
    def slow(*, generator_args, **kwargs):
        assert generator_args["timeout"] == 5
        raise TimeoutExpired("original", 5)

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", slow)
    assert compare(timeout=5) == {"timeout": 30}


def test_results_are_not_overwritten(compare, output):
    output.touch()

    with pytest.raises(FileExistsError):
        compare()


def test_methods_without_the_original_code(output):
    assert find_original(CollectiveInfluence) is original.collective_influence
    assert find_original(degree) is None

    with pytest.raises(ValueError, match="not available: degree"):
        compare_grid(select_variants("degree"), [], 0.1, output)


def test_the_command_fails_if_there_is_a_difference(output, monkeypatch):
    arguments = ["--methods", "CollectiveInfluence:l=2", "--random", "3", "--output"]
    main([*arguments, str(output)])
    assert [row["variant"] for row in read(output)] == ["CollectiveInfluence:l=2"] * 3

    def another(**kwargs):
        return {"removals": [], "prediction_time": 0}

    monkeypatch.setitem(original.ORIGINALS, "CollectiveInfluence", another)
    with pytest.raises(SystemExit, match="1"):
        main([*arguments, str(output.with_name("another.csv"))])


@pytest.mark.parametrize("first, second, expected", [
    ([1, 2], [1, 2], None), ([1, 2], [2, 1], 0), ([1, 2, 3], [1, 2, 4], 2), ([1, 2], [1, 2, 3], 2), ([], [1], 0),
])
def test_first_difference(first, second, expected):
    assert first_difference(first, second) == expected


def test_summary():
    comparisons = pd.DataFrame([
        ("b", "identical", 10), ("a", "different", 20), ("b", "timeout", 90), ("b", "identical", 30),
        ("c", "timeout", 90),
    ], columns=["variant", "outcome", "num_nodes"])

    assert summarize(comparisons).to_dict("list") == {
        "variant": ["b", "a", "c"], "identical": [2, 0, 0], "different": [0, 1, 0], "timeout": [1, 0, 1],
        "max_nodes": [30, 20, 0],
    }


def test_the_random_networks_are_always_the_same():
    first, second = [
        [(name, network.get_edges().tolist()) for name, network in random_networks(10)] for _ in range(2)
    ]

    assert first == second
