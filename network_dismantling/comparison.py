#   This file is part of the Network Dismantling review,
#   proposed in the paper "Robustness and resilience of complex networks"
#   by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson,
#   Hernán A. Makse, Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.
#
#   This is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   The project is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with the code.  If not, see <http://www.gnu.org/licenses/>.

"""Statistics to compare the methods over many networks.

The networks that represent the same system (see :mod:`~network_dismantling.networks`) are not independent: they are
averaged, and count as one.
"""
import logging
from itertools import combinations
from string import ascii_letters
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from network_dismantling.common.storage.run_frame import selection_metric
from network_dismantling.networks import domain_of, review_domains, system_of

logger = logging.getLogger(__name__)

SIGNIFICANCE = 0.05
CONFIDENCE = 0.95
NUM_RESAMPLES = 10_000
# As percentages of the best method on a network, that has 100
WITHIN = [105, 120]


def relative_to_best(
        values: pd.DataFrame,
        descending: bool = False,
        best: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Return how many times worse than the best one of its row each value is: 1 for the best ones.

    Args:
        values: A row for each network, a column for each method. They cannot be negative.
        descending: Whether the highest value is the best.
        best: Compare with these values, one for each row, instead of the best one of the row.
    """
    if best is None:
        best = values.max(axis="columns") if descending else values.min(axis="columns")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = values.rdiv(best, axis="index") if descending else values.div(best, axis="index")

    # Also when the best one is 0
    return ratio.mask(values.eq(best, axis="index"), 1.0)


def _average_systems(table: pd.DataFrame) -> pd.DataFrame:
    return table.groupby(table.index.map(system_of)).mean()


def fixed_candidates(df: pd.DataFrame, metric: str, descending: bool = False) -> pd.DataFrame:
    """Return the runs of each method, with one choice of the parameters for the methods that are the best of a grid.

    The best run on each network is only known after trying the whole grid on it. Here the parameters for a network
    are instead those with the best average on the other ones, leaving out those that represent the same system.
    The average is that of the percentages of the best candidate.

    Args:
        df: Output of :func:`~network_dismantling.common.storage.run_frame.read_candidates`.
        metric: Column that the methods are compared on.
        descending: Whether the highest value is the best.

    Raises:
        ValueError: If a method has no candidate with a result for all its networks, or there are not other networks.
    """
    metric, descending = selection_metric(metric, descending)
    selected = [df[df["candidate"] == df["heuristic"]]]
    for method, runs in df[df["candidate"] != df["heuristic"]].groupby("heuristic", sort=False):
        values = runs.pivot_table(index="network", columns="candidate", values=metric, aggfunc="mean")
        num_candidates = values.shape[1]
        values = values.dropna(axis="columns")
        if values.empty:
            raise ValueError(f"No parameters of {method} have a result for all the networks")
        if values.shape[1] < num_candidates:
            logger.warning(f"{method}: {num_candidates - values.shape[1]} of {num_candidates} candidates are ignored, "
                           f"because they have no results for some networks")

        relative = _average_systems(relative_to_best(values, descending))
        if len(relative) < 2:
            raise ValueError("To choose the parameters on the other networks, at least two different ones are needed")
        choice = {network: relative.drop(system_of(network)).mean().idxmin() for network in values.index}
        selected.append(runs[runs["candidate"] == runs["network"].map(choice)])

    return pd.concat(selected)


def _holm(p_values: np.ndarray) -> np.ndarray:
    """Correct the p-values of many tests, with the method of Holm."""
    order = np.argsort(p_values)
    corrected = np.maximum.accumulate(p_values[order] * np.arange(len(p_values), 0, -1))
    result = np.empty_like(corrected)
    result[order] = np.minimum(corrected, 1)

    return result


def compare_pairs(values: pd.DataFrame) -> pd.DataFrame:
    """Return the p-value of the difference of each pair of methods, corrected for the number of pairs.

    It is the signed-rank test of Wilcoxon on the relative differences, one for each system, with the correction
    of Holm.

    Args:
        values: A row for each network, a column for each method. They cannot be negative.
    """
    pairs = list(combinations(values.columns, 2))
    p_values = []
    for a, b in pairs:
        total = values[a] + values[b]
        # Between -1 and 1. Both are 0 if their sum is
        difference = ((values[a] - values[b]) / total.where(total > 0, 1)).to_frame()
        difference = _average_systems(difference).to_numpy().ravel()
        # The same value does not tell which is better, and is ignored by the test
        p_values.append(wilcoxon(difference).pvalue if difference.any() else 1.0)

    num_systems = values.index.map(system_of).nunique()
    if len(pairs) * 2 / 2 ** num_systems >= SIGNIFICANCE:
        logger.warning(f"{num_systems} different networks are not enough to tell {values.shape[1]} methods apart: "
                       f"no difference can be significant")

    result = pd.DataFrame(1.0, index=values.columns, columns=values.columns)
    for (a, b), p_value in zip(pairs, _holm(np.array(p_values))):
        result.loc[a, b] = result.loc[b, a] = p_value

    return result


def _groups(p_values: pd.DataFrame) -> Dict[str, str]:
    """Return the letters of each method: two methods share one if their difference is not significant.

    Args:
        p_values: Output of :func:`compare_pairs`, from the best method to the worst.
    """
    methods = p_values.index.tolist()
    graph = nx.Graph()
    graph.add_nodes_from(range(len(methods)))
    graph.add_edges_from((i, j) for i, j in combinations(range(len(methods)), 2)
                         if p_values.iat[i, j] >= SIGNIFICANCE)
    groups: List[List[int]] = sorted(sorted(clique) for clique in nx.find_cliques(graph))
    letters = [ascii_letters[k] if k < len(ascii_letters) else f"({k})" for k in range(len(groups))]

    return {
        method: "".join(letter for letter, group in zip(letters, groups) if i in group)
        for i, method in enumerate(methods)
    }


def _confidence_interval(ranks: pd.DataFrame) -> np.ndarray:
    """Return the limits of the average ranks, by drawing the systems again (bootstrap)."""
    num_systems = len(ranks)
    rng = np.random.default_rng(0)
    counts = rng.multinomial(num_systems, np.full(num_systems, 1 / num_systems), size=NUM_RESAMPLES)
    averages = counts @ ranks.to_numpy() / num_systems

    return np.quantile(averages, [(1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2], axis=0)


def _average_ranks(values: pd.DataFrame, descending: bool) -> pd.DataFrame:
    return values.rank(axis="columns", ascending=not descending)


def compare_methods(
        values: pd.DataFrame,
        descending: bool = False,
        fixed_values: Optional[pd.DataFrame] = None,
        best_known: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Return the statistics of each method, from the best average rank to the worst.

    Args:
        values: A row for each network, a column for each method. They cannot be negative.
        descending: Whether the highest value is the best.
        fixed_values: The same, with the output of :func:`fixed_candidates`, for one more column.
        best_known: The value of each network that has 100, instead of that of the best method.

    Raises:
        ValueError: If a value is missing, or there are not at least two methods and two different networks.
    """
    if values.isna().any(axis=None):
        raise ValueError("Some methods have no results for some networks, so their ranks are not comparable. "
                         "Leave out the networks or the methods with --drop-incomplete")
    ranks = _average_ranks(values, descending)
    system_ranks = _average_systems(ranks)
    if values.shape[1] < 2 or len(system_ranks) < 2:
        raise ValueError("The statistics need at least two methods, and two networks of different systems")

    relative = 100 * relative_to_best(values, descending, None if best_known is None else best_known[values.index])
    low, high = _confidence_interval(system_ranks)
    table = pd.DataFrame({"Rank": system_ranks.mean(), "Low": low, "High": high})
    table = table.sort_values("Rank", kind="stable")
    table["Groups"] = _groups(compare_pairs(values[table.index]))
    # With a tolerance, or a method exactly at the limit may be left out by the rounding
    for name, limit in {"Best": 100, **{f"Within {limit}": limit for limit in WITHIN}}.items():
        table[name] = 100 * _average_systems((relative <= limit * (1 + 1e-9)).astype(float)).mean()
    table["Median"] = _average_systems(relative).median()
    if fixed_values is not None:
        table["Fixed"] = _average_systems(_average_ranks(fixed_values, descending)).mean()

    domains = ranks.index.map(lambda network: domain_of(network) or "other")
    if domains.nunique() > 1:
        for domain in [*review_domains, "other"]:
            selected = ranks[domains == domain]
            if not selected.empty:
                table[f"{domain.capitalize()} ({len(selected)})"] = _average_systems(selected).mean()

    return table
