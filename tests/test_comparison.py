"""Statistics over many networks, and choice of the candidates of a grid."""
import numpy as np
import pandas as pd
import pytest

from network_dismantling.common.storage.run_frame import best_candidates
from network_dismantling.comparison import (
    _groups,
    _holm,
    compare_methods,
    compare_pairs,
    fixed_candidates,
    relative_to_best,
)
from network_dismantling.networks import SAME_SYSTEM, domain_of, review_domains, review_networks, system_of


def candidates(*rows):
    df = pd.DataFrame(rows, columns=["network", "heuristic", "candidate", "r_auc", "rem_num", "prediction_time"])

    return df.assign(network_hash=df["network"], threshold=0.1, seed=None, parameters=df["candidate"])


def by_network(**methods):
    """Networks that are not in the review: each is a system."""
    size = len(next(iter(methods.values())))

    return pd.DataFrame(methods, index=[f"n{i}" for i in range(size)], dtype=float)


def test_the_networks_of_the_review_have_a_domain_and_a_system():
    assert len(review_networks) == len(set(review_networks)) == 70
    assert {domain: len(networks) for domain, networks in review_domains.items()} == {
        "biological": 9, "information": 18, "social": 25, "technological": 18,
    }
    assert domain_of("opsahl-powergrid") == "technological"
    assert domain_of("mine") is None

    related = [network for networks in SAME_SYSTEM for network in networks]
    assert len(related) == len(set(related))
    assert set(related) <= set(review_networks)
    assert all(len({domain_of(network) for network in networks}) == 1 for networks in SAME_SYSTEM)
    assert system_of("foodweb-baywet") == system_of("foodweb-baydry") != system_of("maayan-foodweb")
    assert system_of("mine") == "mine"


class TestBestCandidates:
    GRID = (
        ("a", "GDM", "GDM:1", 10, 5, 3.0), ("a", "GDM", "GDM:2", 20, 4, 1.0), ("a", "GDM", "GDM:3", 15, 4, 2.0),
        ("a", "CoreHD", "CoreHD", 12, 5, 0.1),
    )

    @pytest.mark.parametrize("metric, expected", [("r_auc", "GDM:1"), ("rem_num", "GDM:3")])
    def test_they_are_chosen_on_what_is_compared(self, metric, expected):
        assert best_candidates(candidates(*self.GRID), metric)["candidate"].tolist() == [expected, "CoreHD"]

    def test_the_highest_value_can_be_the_best(self):
        best = best_candidates(candidates(*self.GRID), "r_auc", descending=True)

        assert best["candidate"].tolist() == ["GDM:2", "CoreHD"]

    def test_the_times_are_not_those_of_the_fastest_model(self):
        assert best_candidates(candidates(*self.GRID), "prediction_time")["candidate"].tolist() == ["GDM:1", "CoreHD"]


class TestFixedCandidates:
    def test_the_parameters_are_chosen_on_the_other_networks(self):
        df = candidates(
            *[(network, "M", f"M:{model}", auc, 1, 1.0)
              for network, aucs in {"a": (10, 30), "b": (10, 11), "c": (120, 30)}.items()
              for model, auc in enumerate(aucs, start=1)],
            ("a", "degree", "degree", 5, 1, 1.0),
        )
        fixed = fixed_candidates(df, "r_auc").set_index(["network", "heuristic"])["candidate"]

        # E.g. for c, model 1 is the best on both a and b, although model 2 would be better
        assert fixed.to_dict() == {("a", "M"): "M:2", ("b", "M"): "M:2", ("c", "M"): "M:1", ("a", "degree"): "degree"}

    def test_the_networks_of_the_same_system_are_not_used(self):
        df = candidates(*[
            (network, "M", f"M:{model}", auc, 1, 1.0)
            for network, aucs in {"foodweb-baywet": (10, 90), "foodweb-baydry": (10, 90), "c": (30, 20)}.items()
            for model, auc in enumerate(aucs, start=1)
        ])
        fixed = fixed_candidates(df, "r_auc").set_index("network")["candidate"]

        assert fixed.to_dict() == {"foodweb-baywet": "M:2", "foodweb-baydry": "M:2", "c": "M:1"}
        with pytest.raises(ValueError, match="at least two"):
            fixed_candidates(df[df["network"] != "c"], "r_auc")

    def test_candidates_without_some_results_are_ignored(self, caplog):
        rows = [("a", "M", "M:1", 10, 1, 1.0), ("a", "M", "M:2", 20, 1, 1.0), ("b", "M", "M:2", 20, 1, 1.0)]

        assert fixed_candidates(candidates(*rows), "r_auc")["candidate"].tolist() == ["M:2", "M:2"]
        assert "1 of 2 candidates" in caplog.text
        with pytest.raises(ValueError, match="No parameters"):
            fixed_candidates(candidates(rows[0], rows[2]), "r_auc")


class TestStatistics:
    def test_relative_to_best(self):
        values = pd.DataFrame({"x": [2.0, 0.0, 5.0], "y": [4.0, 0.0, 0.0]})

        assert relative_to_best(values).to_numpy().tolist() == [[1, 2], [1, 1], [np.inf, 1]]
        assert relative_to_best(values, descending=True).to_numpy().tolist() == [[2, 1], [1, 1], [1, np.inf]]

    def test_correction_of_holm(self):
        # 0.01 * 4, 0.02 * 3, 0.03 * 2, and the last cannot be lower than the one before
        assert _holm(np.array([0.03, 0.01, 0.055, 0.02])) == pytest.approx([0.06, 0.04, 0.06, 0.06])
        assert _holm(np.array([0.5, 0.9])).tolist() == [1, 1]

    def test_ranks_and_percentages(self):
        table = compare_methods(by_network(x=[10, 10, 10, 10], y=[10, 10.5, 12, 30], z=[40, 40, 40, 20]))

        assert table.index.tolist() == ["x", "y", "z"]
        assert table["Rank"].tolist() == [1.125, 2.125, 2.75]
        assert table["Best"].tolist() == [100, 25, 0]
        assert table["Within 105"].tolist() == [100, 50, 0]
        assert table["Within 120"].tolist() == [100, 75, 0]
        assert table["Median"].tolist() == [100, 112.5, 400]
        assert (table["Low"] <= table["Rank"]).all() and (table["Rank"] <= table["High"]).all()
        # The networks have no domain
        assert table.columns[-1] == "Median"

    def test_the_highest_value_can_be_the_best(self):
        table = compare_methods(by_network(x=[1, 1, 1], y=[2, 2, 2]), descending=True)

        assert table["Rank"].to_dict() == {"y": 1, "x": 2}
        assert table["Median"].to_dict() == {"y": 100, "x": 200}

    def test_the_networks_of_the_same_system_count_as_one(self):
        values = pd.DataFrame({"x": [1, 1, 2, 2], "y": [2, 2, 1, 1]},
                              index=["foodweb-baywet", "foodweb-baydry", "corruption", "advogato"])
        table = compare_methods(values)

        assert table["Rank"].to_dict() == pytest.approx({"y": 4 / 3, "x": 5 / 3})
        assert table["Biological (2)"].to_dict() == {"y": 2, "x": 1}
        assert table["Social (2)"].to_dict() == {"y": 1, "x": 2}

    def test_methods_that_are_different_have_no_letter_in_common(self):
        rng = np.random.default_rng(1)
        values = by_network(good=rng.uniform(10, 11, 20), same=rng.uniform(10, 11, 20), bad=rng.uniform(20, 30, 20))
        p_values = compare_pairs(values)
        groups = compare_methods(values)["Groups"]

        # All the networks agree: the lowest p-value is 2 / 2^20, for the first of three pairs
        assert p_values.loc["good", "bad"] == pytest.approx(3 * 2 / 2 ** 20)
        assert p_values.loc["good", "same"] > 0.05
        assert groups.to_dict() == {"good": "a", "same": "a", "bad": "b"}

    def test_a_method_can_be_in_two_groups(self):
        p_values = pd.DataFrame([[1, 0.5, 0.01], [0.5, 1, 0.5], [0.01, 0.5, 1]], index=list("xyz"), columns=list("xyz"))

        assert _groups(p_values) == {"x": "a", "y": "ab", "z": "b"}

    def test_few_networks_cannot_tell_the_methods_apart(self, caplog):
        table = compare_methods(by_network(x=[1, 1, 1], y=[2, 2, 2]))

        assert table["Groups"].tolist() == ["a", "a"]
        assert "no difference can be significant" in caplog.text

    def test_equal_methods(self):
        assert compare_methods(by_network(x=[1, 0], y=[1, 0]))["Groups"].tolist() == ["a", "a"]

    def test_missing_results(self):
        with pytest.raises(ValueError, match="--drop-incomplete"):
            compare_methods(by_network(x=[1, 1], y=[1, np.nan]))
        with pytest.raises(ValueError, match="at least two"):
            compare_methods(by_network(x=[1, 1]))
