"""Variants of the methods: syntax, names, parameter grid, dependencies."""
import json
from unittest.mock import patch

import numpy as np
import pytest
from graph_tool import Graph

from network_dismantling import registry
from network_dismantling._sorters import dismantling_method, reinsertion_method
from network_dismantling.common.static_dismantlers import lcc_threshold_dismantler, threshold_dismantler
from network_dismantling.common.storage.run_frame import read_run_frame
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.dismantler import (
    check_dependencies,
    dismantle_network,
    parse_variants,
    validate_heuristic_imports,
)
from network_dismantling.registry import all_variants, dismantler_wrapper, find_variant, select_variants


@pytest.fixture(autouse=True)
def empty_registry():
    names = ("dismantling_methods", "reinsertion_methods", "named_variants")
    patches = [patch.dict(getattr(registry, name), clear=True) for name in names]
    for patcher in patches:
        patcher.start()
    yield
    for patcher in patches:
        patcher.stop()


@pytest.fixture
def ranking():
    """A method with two parameters. It removes the nodes by index."""

    @dismantling_method(name="Ranking", short_name="Rk", plot_color="red",
                        parameters={"depth": [1, 2], "weight": [0.5]})
    @dismantler_wrapper
    def ranking(network, depth, weight, **kwargs):
        return network.vertex_index.copy("double").a[::-1] + 1

    return ranking


@pytest.fixture
def put_back_last():
    @reinsertion_method(name="Put Back Last", short_name="PBL", parameters={"count": [1, 2]})
    def put_back_last(network, removed, stop_condition, count, logger):
        return removed[-count:]

    return put_back_last


def keys(variants):
    return [variant.key for variant in variants]


class TestSyntax:
    def test_not_selected_parameters_take_all_the_declared_values(self, ranking):
        assert keys(select_variants("ranking")) == ["ranking:depth=1:weight=0.5", "ranking:depth=2:weight=0.5"]
        assert keys(select_variants("ranking:weight=1,2:depth=2")) == [
            "ranking:depth=2:weight=1.0", "ranking:depth=2:weight=2.0",
        ]

    def test_values_have_the_type_of_the_declared_ones(self, ranking):
        [variant] = select_variants("ranking:depth=7:weight=1e+30")

        assert variant.parameters == {"depth": 7, "weight": 1e30}
        assert type(variant.parameters["depth"]) is int

    def test_the_key_selects_the_same_variant(self, ranking, put_back_last):
        variants = [*all_variants(), *select_variants("ranking:weight=1e+30,0.1+put_back_last")]

        assert [find_variant(variant.key) for variant in variants] == variants

    def test_a_reinsertion_can_follow_every_method(self, ranking, put_back_last):
        variants = select_variants("ranking:depth=1+put_back_last:count=2:order=original,degree")

        assert keys(variants) == [
            "ranking:depth=1:weight=0.5+put_back_last:count=2:order=original:target=threshold",
            "ranking:depth=1:weight=0.5+put_back_last:count=2:order=degree:target=threshold",
        ]
        assert all(variant.includes_reinsertion for variant in variants)
        assert keys([variants[0].dependency]) == ["ranking:depth=1:weight=0.5"]

    @pytest.mark.parametrize("text, message", [
        ("ranking:deph=1", "no parameter 'deph'"),
        ("ranking:depth", "not like parameter=value"),
        ("ranking:depth=", "not like parameter=value"),
        ("ranking:depth=x", "Wrong value for 'depth'"),
        ("ranking+put_back_last:order=random", "'random' is not one of: degree, original"),
        ("ranking+put_back_last+put_back_last", "More than one reinsertion"),
        ("missing", "'missing' is not one of the available methods: ranking"),
        ("ranking+missing", "'missing' is not one of the available methods"),
    ])
    def test_errors_explain_what_is_wrong(self, ranking, put_back_last, text, message):
        with pytest.raises(ValueError, match=message):
            parse_variants([text])

    def test_repeated_variants_are_run_once(self, ranking):
        ranking.add_variant("deep", parameters={"depth": 2, "weight": 0.5})

        assert keys(parse_variants(["deep", "ranking", "all"])) == [
            "ranking:depth=2:weight=0.5", "ranking:depth=1:weight=0.5",
        ]


class TestNames:
    def test_a_name_does_not_change_the_identity(self, ranking, put_back_last):
        ranking.add_variant("deep", parameters={"depth": 2, "weight": 0.5}, short_name="Deep", plot_color="blue")

        assert find_variant("deep") is find_variant("ranking:depth=2")
        assert find_variant("deep").key == "ranking:depth=2:weight=0.5"
        assert find_variant("deep").plot_color == "blue"
        assert keys(select_variants("deep+put_back_last:count=1:order=degree")) == [
            "ranking:depth=2:weight=0.5+put_back_last:count=1:order=degree:target=threshold"
        ]

    def test_default_labels(self, ranking, put_back_last):
        named = ranking.add_variant("best", {"depth": 1, "weight": 0.5}, put_back_last,
                                    {"count": 1, "order": "degree", "target": "threshold"})
        [other] = select_variants("ranking:depth=2+put_back_last:count=1:order=degree")

        assert named.short_name == "Rk (depth=1, weight=0.5) +R"
        assert other.short_name == "Rk (depth=2, weight=0.5) +PBL (count=1, order=degree, target=threshold)"
        assert other.plot_color == "red"

    def test_wrong_names_are_rejected(self, ranking):
        ranking.add_variant("deep", {"depth": 2, "weight": 0.5})

        with pytest.raises(ValueError, match="already used"):
            ranking.add_variant("deep", {"depth": 1, "weight": 0.5})
        with pytest.raises(ValueError, match="needs a value for: depth, weight"):
            ranking.add_variant("other", {"depth": 1})


@pytest.mark.parametrize("parameters, message", [
    ({"dept": [1]}, "no argument 'dept'"),
    ({"logger": [1]}, "cannot be the name"),
    ({"depth": []}, "non-empty list"),
    ({"depth": "abc"}, "non-empty list"),
    ({"depth": [1, 2.0]}, "different types"),
    ({"depth": ["a:b"]}, "invalid characters"),
    ({"depth": [None]}, "not a number or a string"),
])
def test_wrong_grids_are_rejected_when_the_method_is_registered(parameters, message):
    with pytest.raises(ValueError, match=message):
        @dismantling_method(short_name="W", parameters=parameters)
        def wrong(network, depth, logger=None, **kwargs):
            pass


class TestDependencies:
    @staticmethod
    def register(key, depends_on=None, **kwargs):
        def function(network, **_):
            pass

        function.__name__ = key
        return dismantling_method(short_name=key, depends_on=depends_on, **kwargs)(function)

    def test_dependencies_are_added_before_the_methods(self):
        self.register("a")
        self.register("b", depends_on="a")
        self.register("c", depends_on="b")
        self.register("d", depends_on="a")

        assert keys(check_dependencies(parse_variants(["c", "d", "b"]))) == ["a", "b", "c", "d"]

    def test_a_reinsertion_needs_the_run_without_it(self, ranking, put_back_last):
        variants = parse_variants(["ranking:depth=2+put_back_last:count=1:order=degree"])

        assert keys(check_dependencies(variants)) == [
            "ranking:depth=2:weight=0.5",
            "ranking:depth=2:weight=0.5+put_back_last:count=1:order=degree:target=threshold",
        ]

    def test_cycles_are_rejected(self):
        self.register("a", depends_on="b")
        self.register("b", depends_on="a")

        with pytest.raises(ValueError, match="Cyclic dependency: a -> b -> a"):
            check_dependencies(parse_variants(["a"]))

    def test_a_dependency_must_be_one_variant(self, ranking):
        self.register("a", depends_on="ranking")

        with pytest.raises(ValueError, match="2 variants: choose one"):
            check_dependencies(parse_variants(["a"]))

    def test_methods_that_need_a_missing_package_are_discarded(self):
        self.register("a", required_imports=["numpy"])
        self.register("b", required_imports=["numpy", "a_missing_package"])

        assert keys(validate_heuristic_imports(parse_variants(["a", "b"]))) == ["a"]


def test_every_variant_is_a_run(ranking, put_back_last, tmp_path):
    ranking.add_variant("deep_r", {"depth": 2, "weight": 0.5}, put_back_last,
                        {"count": 1, "order": "original", "target": "threshold"})
    path = tmp_path / "path.gt"
    Graph([(i, i + 1) for i in range(9)], directed=False).save(str(path))
    store = RunStore(tmp_path / "runs")

    variants = check_dependencies(parse_variants(["ranking", "deep_r"]))
    assert dismantle_network(path, variants, threshold=0.3, output_store=store) == []

    runs = store.read(columns=["run_id", "method", "parameters", "reinsertion", "source_run_id", "rem_num"])
    assert runs["method"].tolist() == ["ranking"] * 3
    assert [json.loads(text)["depth"] for text in runs["parameters"]] == [1, 2, 2]
    assert runs["reinsertion"].iloc[2] == "put_back_last:count=1:order=original:target=threshold"
    assert runs["source_run_id"].iloc[2] == runs["run_id"].iloc[1]
    assert runs["run_id"].nunique() == 3

    assert read_run_frame(store.path)["heuristic"].tolist() == [
        "ranking:depth=1:weight=0.5", "ranking:depth=2:weight=0.5", "deep_r",
    ]


def test_results_of_unknown_methods_can_be_read(ranking, tmp_path):
    """E.g. those of GDM, where PyTorch is not installed."""
    path = tmp_path / "path.gt"
    Graph([(i, i + 1) for i in range(9)], directed=False).save(str(path))
    store = RunStore(tmp_path / "runs")
    dismantle_network(path, select_variants("ranking:depth=1"), threshold=0.3, output_store=store)

    with patch.dict(registry.dismantling_methods, clear=True):
        assert read_run_frame(store.path)["heuristic"].tolist() == ["ranking:depth=1:weight=0.5"]


class TestBestOfAGrid:
    """A parameter tuned on each network, as the model of GDM: all the runs are stored, one is the result."""

    # Vertices of the path 0-1-...-8, with a target LCC size of 3
    SCORES = {"good": [2, 5], "early": [1, 3, 5], "late": [0, 1, 2, 3, 4, 5]}

    @pytest.fixture
    def tuned(self):
        @dismantling_method(short_name="T", parameters={"model": ["late", "good"]}, best_of="model",
                            choices={"model": ["late", "good", "early"]}, lcc_only=True)
        @dismantler_wrapper(dismantler=lcc_threshold_dismantler)
        def tuned(network, model, **kwargs):
            scores = np.zeros(network.num_vertices())
            scores[self.SCORES[model]] = np.arange(len(self.SCORES[model]), 0, -1)
            return scores

        return tuned

    @pytest.fixture
    def path(self, tmp_path):
        path = tmp_path / "path.gt"
        Graph([(i, i + 1) for i in range(8)], directed=False).save(str(path))

        return path

    def test_the_method_is_one_variant_and_all_the_candidates_are_run(self, tuned, put_back_last):
        [best] = select_variants("tuned")

        assert best.key == "tuned"
        assert keys(parse_variants(["tuned"])) == ["tuned:model=late", "tuned:model=good"]
        assert keys(parse_variants(["tuned:model=early"])) == ["tuned:model=early"]
        assert keys(check_dependencies(parse_variants(["tuned+put_back_last:count=1:order=degree"]))) == [
            f"tuned:model={model}{reinsertion}"
            for model in ("late", "good")
            for reinsertion in ("", "+put_back_last:count=1:order=degree:target=threshold")
        ]

    def test_only_the_candidates_can_be_run(self, tuned):
        [best] = select_variants("tuned")

        with pytest.raises(ValueError, match="run its candidates"):
            best.run(Graph(), stop_condition=1)

    def test_the_choices_are_checked(self, tuned):
        with pytest.raises(ValueError, match="'other' is not one of: late, good, early"):
            select_variants("tuned:model=other")
        with pytest.raises(ValueError, match="not among its choices"):
            dismantling_method(short_name="W", parameters={"model": ["a"]}, choices={"model": ["b"]})(
                lambda network, model: None
            )
        with pytest.raises(ValueError, match="no parameter 'depth'"):
            dismantling_method(short_name="W", parameters={"model": ["a"]}, best_of="depth")(
                lambda network, model: None
            )

    def test_the_best_candidate_is_read_for_each_network(self, tuned, path, tmp_path):
        tuned.add_variant("Tuned", name="The best")
        other_path = path.with_stem("other")
        Graph([(i, i + 1) for i in range(8)] + [(0, 2)], directed=False).save(str(other_path))
        store = RunStore(tmp_path / "runs")
        for network_path in (path, other_path):
            assert dismantle_network(network_path, parse_variants(["Tuned"]), 0.3, store) == []

        assert store.read()["method"].tolist() == ["tuned"] * 4
        candidates = read_run_frame(store.path, all_candidates=True)
        assert candidates["heuristic"].tolist() == ["tuned:model=late", "tuned:model=good"] * 2

        results = read_run_frame(store.path, include_removals=True)
        assert results["network"].tolist() == ["path", "other"]
        assert results["heuristic"].tolist() == ["Tuned", "Tuned"]
        assert results["r_auc"].tolist() == candidates.groupby("network", sort=False)["r_auc"].min().tolist()
        assert [removal["id"] for removal in results["removals"].iloc[0]] == [2, 5]

    def test_the_reinsertion_can_keep_the_size_that_was_reached(self, tuned, path, tmp_path):
        targets = []

        @reinsertion_method(name="Nothing", short_name="N")
        def nothing(network, removed, stop_condition, logger):
            targets.append(stop_condition)
            return removed[:0]

        # The target is ceil(9 * 0.4) = 4 nodes, and this model leaves 3
        variants = parse_variants(["tuned:model=good+nothing:order=original:target=threshold,reached"])
        assert dismantle_network(path, check_dependencies(variants), 0.4, RunStore(tmp_path / "runs")) == []

        assert targets == [4, 3]


@pytest.mark.parametrize("lcc_only, expected", [(True, [1, 4]), (False, [1, 0, 4])])
def test_the_removal_rule_of_the_method_also_applies_after_the_reinsertion(put_back_last, lcc_only, expected):
    """Node 0 is alone after the first removal: only the methods made that way skip it."""
    @dismantling_method(short_name="M", lcc_only=lcc_only)
    @dismantler_wrapper(dismantler=lcc_threshold_dismantler if lcc_only else threshold_dismantler)
    def method(network, **kwargs):
        pass

    network = Graph([(i, i + 1) for i in range(7)], directed=False)
    network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=range(8))
    [variant] = select_variants("method+put_back_last:count=1:order=original")

    run = variant.run(network, stop_condition=3, dependency_removals=[1, 0, 4, 7], dependency_lcc_size=2)

    assert [removal.node_id for removal in run["removals"]] == expected
