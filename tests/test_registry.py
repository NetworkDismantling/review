"""Variants of the methods: syntax, names, parameter grid, dependencies."""
import json
from unittest.mock import patch

import numpy as np
import pytest
from graph_tool import Graph

from network_dismantling import registry
from network_dismantling._sorters import dismantling_method, reinsertion_method
from network_dismantling.common.cli_arguments import parse_variants, with_available_packages
from network_dismantling.common.dataset_providers import load_network
from network_dismantling.common.static_dismantlers import lcc_threshold_dismantler, threshold_dismantler
from network_dismantling.common.storage.run_frame import read_run_frame
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.registry import (
    DismantlingMethod,
    MethodVariant,
    Parameter,
    Variant,
    all_variants,
    dismantler_wrapper,
    find_variant,
    register_dismantling_method,
    select_variants,
)
from network_dismantling.runner import run_grid, with_dependencies


@pytest.fixture(autouse=True)
def empty_registry():
    names = ("dismantling_methods", "reinsertion_methods", "named_variants")
    patches = [patch.dict(getattr(registry, name), clear=True) for name in names]
    for patcher in patches:
        patcher.start()
    yield
    for patcher in patches:
        patcher.stop()


def declare_ranking(**kwargs):
    """Register a method with two parameters. It removes the nodes by index."""

    @dismantling_method(name="Ranking", short_name="Rk", plot_color="red",
                        parameters={"depth": [1, 2], "weight": [0.5]}, **kwargs)
    @dismantler_wrapper
    def ranking(network, depth, weight, **kwargs):
        return network.vertex_index.copy("double").a[::-1] + 1

    return ranking


@pytest.fixture
def ranking():
    return declare_ranking()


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
        ("ranking:depth=x", "Wrong value for 'depth' in 'ranking:depth=x': 'x' is not an integer"),
        ("ranking:depth=1.5", "'1.5' is not an integer"),
        ("ranking:weight=high", "'high' is not a decimal number"),
        ("ranking:weight=nan", "nan is not a finite number"),
        ("ranking+put_back_last:order=random", "'random' is not one of: degree, original"),
        ("ranking+put_back_last+put_back_last", "More than one reinsertion"),
        ("missing", "'missing' is not one of the available methods: ranking"),
        ("ranking+missing", "'missing' is not one of the available methods"),
    ])
    def test_errors_explain_what_is_wrong(self, ranking, put_back_last, text, message):
        with pytest.raises(ValueError, match=message):
            parse_variants([text])

    def test_repeated_variants_are_run_once(self):
        declare_ranking(variants=[Variant("deep", {"depth": 2, "weight": 0.5})])

        assert keys(parse_variants(["deep", "ranking", "all"])) == [
            "ranking:depth=2:weight=0.5", "ranking:depth=1:weight=0.5",
        ]


class TestAcceptedValues:
    @pytest.fixture
    def limited(self):
        @dismantling_method(short_name="L", parameters={
            "seed": Parameter([5], minimum=0, maximum=10), "sigma": Parameter([1], choices=[1, 2]),
        })
        def limited(network, seed, sigma, **kwargs):
            pass

        return limited

    def test_the_limits_are_included(self, limited):
        assert keys(select_variants("limited:seed=0,10:sigma=2")) == [
            "limited:seed=0:sigma=2", "limited:seed=10:sigma=2",
        ]

    @pytest.mark.parametrize("text, message", [
        ("limited:seed=-1", "Wrong value for 'seed' in 'limited:seed=-1': -1 is less than 0"),
        ("limited:seed=3,11", "11 is greater than 10"),
        ("limited:sigma=3", "'3' is not one of: 1, 2"),
    ])
    def test_the_text_is_checked(self, limited, text, message):
        with pytest.raises(ValueError, match=message):
            parse_variants([text])

    @pytest.mark.parametrize("seed, message", [(11, "11 is greater than 10"), (1.0, "1.0 is not an integer")])
    def test_variants_that_do_not_come_from_a_text_are_checked_too(self, limited, seed, message):
        with pytest.raises(ValueError, match=f"Wrong value for 'seed' of limited: {message}"):
            MethodVariant(limited, {"seed": seed, "sigma": 1})

    def test_the_names_do_not_repeat_the_only_default_value(self, limited):
        [default], [other] = select_variants("limited"), select_variants("limited:seed=3")

        assert (default.key, default.short_key, default.short_name) == ("limited:seed=5:sigma=1", "limited", "L")
        assert (other.short_key, other.short_name) == ("limited:seed=3", "L (seed=3)")
        assert find_variant(default.short_key) == default
        assert find_variant(other.short_key) == other


class TestNames:
    def test_a_name_does_not_change_the_identity(self, put_back_last):
        declare_ranking(variants=[
            Variant("deep", {"depth": 2, "weight": 0.5}, short_name="Deep", plot_color="blue"),
        ])

        assert find_variant("deep") is find_variant("ranking:depth=2")
        assert find_variant("deep").key == "ranking:depth=2:weight=0.5"
        assert find_variant("deep").plot_color == "blue"
        assert keys(select_variants("deep+put_back_last:count=1:order=degree")) == [
            "ranking:depth=2:weight=0.5+put_back_last:count=1:order=degree:target=threshold"
        ]

    def test_the_other_parameters_of_a_name_can_be_set(self, put_back_last):
        reinsertion = put_back_last.variant(count=1, order="degree", target="threshold")
        declare_ranking(variants=[Variant("deep_r", {"depth": 2, "weight": 0.5}, reinsertion)])

        assert keys(select_variants("deep_r:weight=1,0.5")) == [
            "ranking:depth=2:weight=1.0+put_back_last:count=1:order=degree:target=threshold",
            find_variant("deep_r").key,
        ]
        for text, message in [
            ("deep_r:depth=1", "'depth' is already set by deep_r: use ranking instead"),
            ("deep_r:dept=1", "ranking has no parameter 'dept'"),
            ("deep_r:weight=1+put_back_last", "deep_r already has a reinsertion"),
        ]:
            with pytest.raises(ValueError, match=message):
                select_variants(text)

    def test_default_labels(self, put_back_last):
        reinsertion = put_back_last.variant(count=1, order="degree", target="threshold")
        [named] = declare_ranking(variants=[Variant("best", {"depth": 1, "weight": 0.5}, reinsertion)]).variants
        [other] = select_variants("ranking:depth=2+put_back_last:count=1:order=degree")

        assert named.short_name == "Rk (depth=1) +R"
        assert other.short_name == "Rk (depth=2) + PBL (count=1, order=degree)"
        assert other.plot_color == "red"

    def test_wrong_names_are_rejected(self, put_back_last):
        deep = Variant("deep", {"depth": 2, "weight": 0.5})
        with pytest.raises(ValueError, match="needs a value for: depth, weight"):
            declare_ranking(variants=[Variant("other", {"depth": 1})])
        with pytest.raises(ValueError, match="needs a value for: count, order, target"):
            put_back_last.variant(count=1)
        with pytest.raises(ValueError, match="ranking is already used"):
            declare_ranking(variants=[Variant("ranking", {"depth": 1, "weight": 0.5})])
        with pytest.raises(ValueError, match="deep is already used"):
            declare_ranking(variants=[deep, deep])
        # Nothing is left of the wrong declarations
        assert registry.dismantling_methods == {} and registry.named_variants == {}

        declare_ranking(variants=[deep])
        with pytest.raises(ValueError, match="deep is already used"):
            declare_ranking(key="other", variants=[deep])
        with pytest.raises(ValueError, match="deep is already used"):
            declare_ranking(key="deep")

    def test_a_method_can_be_declared_again(self, caplog):
        declare_ranking(variants=[Variant("deep", {"depth": 2, "weight": 0.5})])
        again = declare_ranking(variants=[Variant("low", {"depth": 1, "weight": 0.5})])

        assert "replaces the method with the same name" in caplog.text
        assert registry.dismantling_methods == {"ranking": again}
        assert list(registry.named_variants) == ["low"]

    def test_unknown_arguments_are_rejected(self):
        with pytest.raises(TypeError, match="unknown argument 'plot_colour'"):
            declare_ranking(plot_colour="red")

    def test_methods_can_be_registered_without_the_decorator(self, ranking):
        method = DismantlingMethod(ranking.function, short_name="A", key="another", parameters={"depth": [3]})
        register_dismantling_method(method)

        assert keys(select_variants("another")) == ["another:depth=3"]
        assert method.license_file == ranking.license_file


class TestReinsertionThatIsPartOfTheMethod:
    KEY = "+put_back_last:count=1:order=original:target=threshold"

    @pytest.fixture
    def complete(self, put_back_last):
        return declare_ranking(
            reinsertion=put_back_last.variant(count=1, order="original", target="threshold"),
            variants=[
                Variant("deep", {"depth": 2, "weight": 0.5}),
                Variant("raw", {"depth": 2, "weight": 0.5}, reinsertion=None),
            ],
        )

    def test_the_name_alone_is_the_whole_method(self, complete):
        shallow, deep = select_variants("ranking")

        assert shallow.key == f"ranking:depth=1:weight=0.5{self.KEY}"
        assert shallow.short_key == "ranking:depth=1"
        assert (shallow.name, shallow.short_name) == ("Ranking (depth=1)", "Rk (depth=1)")
        assert shallow.includes_reinsertion
        assert deep is find_variant("deep")

    def test_the_reinsertion_can_be_left_out(self, complete):
        shallow, deep = select_variants("ranking+none")

        assert (shallow.key, shallow.short_key) == ("ranking:depth=1:weight=0.5+none", "ranking:depth=1+none")
        assert shallow.name == "Ranking (depth=1) without reinsertion"
        assert shallow.short_name == "Rk (depth=1) -R"
        assert not shallow.includes_reinsertion
        assert find_variant("ranking:depth=1").dependency == shallow
        assert deep is find_variant("deep+none") is find_variant("raw")

    def test_the_reinsertion_can_be_replaced(self, complete):
        [other] = select_variants("deep+put_back_last:count=2:order=degree")

        assert other.key == "ranking:depth=2:weight=0.5+put_back_last:count=2:order=degree:target=threshold"
        assert other.short_name == "Rk (depth=2) + PBL (count=2, order=degree)"

    def test_none_is_also_accepted_by_the_other_methods(self, ranking):
        assert select_variants("ranking+none") == select_variants("ranking")
        assert keys(select_variants("ranking:depth=1+none")) == ["ranking:depth=1:weight=0.5"]

    def test_none_is_not_the_name_of_a_reinsertion(self):
        with pytest.raises(ValueError, match="cannot be the name"):
            @reinsertion_method(short_name="N")
            def none(network, removed, stop_condition, logger):
                pass

    def test_the_results_tell_whether_there_is_the_reinsertion(self, complete, tmp_path):
        path = tmp_path / "path.gt"
        Graph([(i, i + 1) for i in range(9)], directed=False).save(str(path))
        store = RunStore(tmp_path / "runs")
        variants = with_dependencies(parse_variants(["ranking:depth=1", "deep"]))
        assert run_grid([path], variants, threshold=0.3, output_store=store) == []

        assert read_run_frame(store.path)["heuristic"].tolist() == [
            "ranking:depth=1+none", "ranking:depth=1", "raw", "deep",
        ]
        # E.g. a package is missing: the run without the reinsertion must not look like the whole method
        with patch.dict(registry.dismantling_methods, clear=True), patch.dict(registry.named_variants, clear=True):
            assert read_run_frame(store.path)["heuristic"].tolist() == [
                f"ranking:depth={depth}:weight=0.5{reinsertion}"
                for depth in (1, 2) for reinsertion in ("+none", self.KEY)
            ]

    def test_runs_without_reinsertion_are_not_repeated_if_it_becomes_part_of_the_method(self, put_back_last, tmp_path):
        path = tmp_path / "path.gt"
        Graph([(i, i + 1) for i in range(9)], directed=False).save(str(path))
        store = RunStore(tmp_path / "runs")
        declare_ranking()
        run_grid([path], select_variants("ranking:depth=1"), threshold=0.3, output_store=store)
        declare_ranking(reinsertion=put_back_last.variant(count=1, order="original", target="threshold"))

        variants = with_dependencies(parse_variants(["ranking:depth=1"]))
        assert run_grid([path], variants, 0.3, store) == []

        assert read_run_frame(store.path)["heuristic"].tolist() == [
            "ranking:depth=1+none", "ranking:depth=1",
        ]


@pytest.mark.parametrize("parameters, message", [
    ({"dept": [1]}, "no argument 'dept'"),
    ({"logger": [1]}, "cannot be the name"),
    ({"depth": []}, "non-empty list"),
    ({"depth": "abc"}, "non-empty list"),
    ({"depth": [1, 2.0]}, "different types"),
    ({"depth": ["a:b"]}, "invalid characters"),
    ({"depth": [None]}, "not a number or a string"),
    ({"depth": lambda: Parameter([0, 1], minimum=1)}, "0 is less than 1"),
    ({"depth": lambda: Parameter([1, 2], maximum=1)}, "2 is greater than 1"),
    ({"depth": lambda: Parameter([1, 2], choices=[1, 3])}, "'2' is not one of: 1, 3"),
    ({"depth": lambda: Parameter(["a"], choices=["b"])}, "'a' is not one of: b"),
    ({"depth": lambda: Parameter(["a"], minimum=1)}, "only numbers"),
])
def test_wrong_grids_are_rejected_when_the_method_is_registered(parameters, message):
    with pytest.raises(ValueError, match=message):
        parameters = {name: values() if callable(values) else values for name, values in parameters.items()}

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

        assert keys(with_dependencies(parse_variants(["c", "d", "b"]))) == ["a", "b", "c", "d"]

    def test_a_reinsertion_needs_the_run_without_it(self, ranking, put_back_last):
        variants = parse_variants(["ranking:depth=2+put_back_last:count=1:order=degree"])

        assert keys(with_dependencies(variants)) == [
            "ranking:depth=2:weight=0.5",
            "ranking:depth=2:weight=0.5+put_back_last:count=1:order=degree:target=threshold",
        ]

    def test_cycles_are_rejected(self):
        self.register("a", depends_on="b")
        self.register("b", depends_on="a")

        with pytest.raises(ValueError, match="Cyclic dependency: a -> b -> a"):
            with_dependencies(parse_variants(["a"]))

    def test_a_dependency_must_be_one_variant(self, ranking):
        self.register("a", depends_on="ranking")

        with pytest.raises(ValueError, match="2 variants: choose one"):
            with_dependencies(parse_variants(["a"]))

    def test_methods_that_need_a_missing_package_are_discarded(self):
        self.register("a", required_imports=["numpy"])
        self.register("b", required_imports=["numpy", "a_missing_package"])

        assert keys(with_available_packages(parse_variants(["a", "b"]))) == ["a"]


def test_every_variant_is_a_run(put_back_last, tmp_path):
    reinsertion = put_back_last.variant(count=1, order="original", target="threshold")
    declare_ranking(variants=[Variant("deep_r", {"depth": 2, "weight": 0.5}, reinsertion)])
    path = tmp_path / "path.gt"
    Graph([(i, i + 1) for i in range(9)], directed=False).save(str(path))
    store = RunStore(tmp_path / "runs")

    variants = with_dependencies(parse_variants(["ranking", "deep_r"]))
    assert run_grid([path], variants, threshold=0.3, output_store=store) == []

    runs = store.read(columns=["run_id", "method", "parameters", "reinsertion", "source_run_id", "rem_num"])
    assert runs["method"].tolist() == ["ranking"] * 3
    assert [json.loads(text)["depth"] for text in runs["parameters"]] == [1, 2, 2]
    assert runs["reinsertion"].iloc[2] == "put_back_last:count=1:order=original:target=threshold"
    assert runs["source_run_id"].iloc[2] == runs["run_id"].iloc[1]
    assert runs["run_id"].nunique() == 3

    assert read_run_frame(store.path)["heuristic"].tolist() == [
        "ranking:depth=1", "ranking:depth=2", "deep_r",
    ]


def test_results_of_unknown_methods_can_be_read(ranking, tmp_path):
    """E.g. those of GDM, where PyTorch is not installed."""
    path = tmp_path / "path.gt"
    Graph([(i, i + 1) for i in range(9)], directed=False).save(str(path))
    store = RunStore(tmp_path / "runs")
    run_grid([path], select_variants("ranking:depth=1"), threshold=0.3, output_store=store)

    with patch.dict(registry.dismantling_methods, clear=True):
        assert read_run_frame(store.path)["heuristic"].tolist() == ["ranking:depth=1:weight=0.5"]


class TestBestOfAGrid:
    """A parameter tuned on each network, as the model of GDM: all the runs are stored, one is the result."""

    # Vertices of the path 0-1-...-8, with a target LCC size of 3
    SCORES = {"good": [2, 5], "early": [1, 3, 5], "late": [0, 1, 2, 3, 4, 5]}

    @pytest.fixture
    def tuned(self):
        @dismantling_method(short_name="T", best_of=["model"],
                            parameters={"model": Parameter(["late", "good"], choices=["late", "good", "early"])},
                            lcc_only=True,
                            variants=[Variant("Tuned", name="The best")])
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

    def test_the_function_can_be_called_without_a_logger(self, tuned, path):
        run = tuned.function(network=load_network(path), stop_condition=3, generator_args={"model": "good"})

        assert run["rem_num"] == 2

    def test_the_method_is_one_variant_and_all_the_candidates_are_run(self, tuned, put_back_last):
        [best] = select_variants("tuned")

        assert (best.key, best.alias) == ("tuned", "Tuned")
        assert keys(parse_variants(["tuned"])) == ["tuned:model=late", "tuned:model=good"]
        assert keys(parse_variants(["tuned:model=early"])) == ["tuned:model=early"]
        assert keys(with_dependencies(parse_variants(["tuned+put_back_last:count=1:order=degree"]))) == [
            f"tuned:model={model}{reinsertion}"
            for model in ("late", "good")
            for reinsertion in ("", "+put_back_last:count=1:order=degree:target=threshold")
        ]

    def test_only_the_candidates_can_be_run(self, tuned):
        [best] = select_variants("tuned")

        with pytest.raises(ValueError, match="no value for: model. Run its candidates"):
            best.run(Graph(), stop_condition=1)

    @pytest.fixture
    def trained(self):
        """Two parameters to tune, and a model for some of their values only. The last two are not run by default."""

        @dismantling_method(
            short_name="M",
            parameters={
                "layers": Parameter(["10", "10_10"], choices=["10", "10_10", "7"]),
                "heads": Parameter(["1", "5", "1_1"], choices=["1", "5", "1_1", "2"]),
                "seed": Parameter([0], choices=[0, 1]),
                "target": [5],
            },
            best_of=["layers", "heads", "seed"],
            combinations=[
                {"layers": layers, "heads": heads, "seed": seed}
                for layers, heads, seed in [
                    ("10", "1", 0), ("10", "5", 0), ("10_10", "1_1", 0), ("10", "1", 1), ("7", "2", 0),
                ]
            ],
        )
        def trained(network, layers, heads, seed, target, **kwargs):
            pass

        return trained

    @pytest.mark.parametrize("text, expected", [
        ("trained", ["heads=1:layers=10", "heads=5:layers=10", "heads=1_1:layers=10_10"]),
        ("trained:layers=10", ["heads=1:layers=10", "heads=5:layers=10"]),
        ("trained:heads=5,1_1", ["heads=5:layers=10", "heads=1_1:layers=10_10"]),
        ("trained:seed=1", ["heads=1:layers=10:seed=1"]),
        # None of its values is a default one, but there is only one model like that
        ("trained:layers=7", ["heads=2:layers=7"]),
        ("trained:target=6:layers=10:heads=5", ["heads=5:layers=10:target=6"]),
    ])
    def test_only_the_combinations_that_exist_are_run(self, trained, text, expected):
        assert [variant.short_key for variant in parse_variants([text])] == [f"trained:{values}" for values in expected]

    def test_the_combinations_of_a_grid_that_do_not_exist_are_skipped(self, trained, caplog):
        variants = parse_variants(["trained:layers=10,10_10:heads=5,1_1"])

        assert [variant.short_key for variant in variants] == [
            "trained:heads=5:layers=10", "trained:heads=1_1:layers=10_10",
        ]
        assert "skipped: trained:heads=1_1:layers=10:target=5, trained:heads=5:layers=10_10:target=5" in caplog.text

    def test_a_combination_that_does_not_exist_is_an_error(self, trained):
        with pytest.raises(ValueError, match="cannot be run with this combination of values: trained:heads=1_1:layers"):
            parse_variants(["trained:layers=10:heads=1_1"])
        with pytest.raises(ValueError, match="'3' is not one of: 0, 1"):
            parse_variants(["trained:seed=3"])

    def test_the_best_of_some_combinations_has_its_own_name(self, trained):
        [some] = select_variants("trained:layers=10")

        assert (some.short_key, some.short_name) == ("trained:layers=10", "M (layers=10)")
        assert [variant.short_name for variant in some.candidates] == [
            "M (layers=10) (heads=1)", "M (layers=10) (heads=5)",
        ]

    def test_wrong_combinations_are_rejected_when_the_method_is_registered(self):
        def function(network, a, b):
            pass

        for combination, message in [({"a": 1}, "not of the parameters to tune"), ({"a": 1, "b": 3}, "greater than 2")]:
            with pytest.raises(ValueError, match=message):
                DismantlingMethod(function, "W", parameters={"a": [1], "b": Parameter([1], maximum=2)},
                                  best_of=["a", "b"], combinations=[combination])
        with pytest.raises(ValueError, match="must be a list"):
            DismantlingMethod(function, "W", parameters={"a": [1], "b": [1]}, best_of="a")

    def test_the_choices_are_checked(self, tuned):
        with pytest.raises(ValueError, match="'other' is not one of: late, good, early"):
            select_variants("tuned:model=other")
        with pytest.raises(ValueError, match="no parameter 'depth'"):
            dismantling_method(short_name="W", parameters={"model": ["a"]}, best_of=["depth"])(
                lambda network, model: None
            )

    def test_the_best_candidate_is_read_for_each_network(self, tuned, path, tmp_path):
        other_path = path.with_stem("other")
        Graph([(i, i + 1) for i in range(8)] + [(0, 2)], directed=False).save(str(other_path))
        store = RunStore(tmp_path / "runs")
        for network_path in (path, other_path):
            assert run_grid([network_path], parse_variants(["Tuned"]), 0.3, store) == []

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
        assert run_grid([path], with_dependencies(variants), 0.4, RunStore(tmp_path / "runs")) == []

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
