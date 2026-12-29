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
"""Compare the methods in a table, as percentages of the best one for each network.

The best method on a network has 100, and one that needs twice as much has 200. The last row is the average
over the networks. Methods without reinsertion come first, from the best to the worst.

With --best-known, 100 is instead the best result known for the network, see 'ndbench best'.

Synthetic networks can be grouped by the parameters of their model, that are read from their names. E.g.
Erdos_Renyi_n1000_m3000_undirected_1 is an instance of ER (1k).

With --statistics there is a row for each method, with its average rank over the networks, the confidence interval,
and the methods that cannot be told apart from it.
"""
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd
import parse

from network_dismantling.best_known import best_known_values
from network_dismantling.common.cli_arguments import (
    add_results_arguments,
    add_verbosity_argument,
    make_parser,
    results_directory,
    setup_logging,
)
from network_dismantling.common.humanize_helper import intword
from network_dismantling.common.storage.run_frame import best_candidates, read_candidates
from network_dismantling.comparison import compare_methods, fixed_candidates, relative_to_best
from network_dismantling.plot import get_short_name, rename_networks, replace_labels, select_runs
from network_dismantling.registry import all_variants

logger = logging.getLogger(__name__)

_SYNTHETIC_NAME = parse.compile("{type}_n{num_nodes:d}_{}_{instance_num:d}")
# E.g. LFRp1_N16384_k6.0_maxk128_mu0.1_t12.2_t21.0_minc128_maxc640_S0_i10
_LFR_NAME = parse.compile(
    "{type}_N{num_nodes:d}_k{avg_degree:f}_maxk{max_degree:d}_mu{mu:f}_t1{t1:f}_t2{t2:f}"
    "_minc{min_comm:d}_maxc{max_comm:d}{}_i{instance_num:d}"
)
_MODEL_NAMES = {
    "Erdos_Renyi": "ER",
    "planted_sbm": "SBM",
    "static_power_law": "CM",
    "LFRp1": "LFR p1",
}


def _parse_name(network: str, *patterns: parse.Parser) -> parse.Result:
    result = next((result for pattern in patterns if (result := pattern.parse(network)) is not None), None)
    if result is None:
        raise ValueError(f"The name of {network} does not describe a synthetic network")

    return result


def _model_name(info: parse.Result) -> str:
    return f"{_MODEL_NAMES.get(info['type'], info['type'])} ({intword(info['num_nodes'])})"


def _real_row(network: str) -> Dict[str, Any]:
    return {"Network": rename_networks.get(network, network)}


def _synthetic_row(network: str) -> Dict[str, Any]:
    return {"Network": _model_name(_parse_name(network, _SYNTHETIC_NAME, _LFR_NAME))}


def _lfr_row(network: str) -> Dict[str, Any]:
    info = _parse_name(network, _LFR_NAME)

    return {
        "Name": _model_name(info),
        "Num Nodes": info["num_nodes"],
        "Avg Degree": info["avg_degree"],
        "Max Degree": info["max_degree"],
        "Mu": info["mu"],
        "T1": info["t1"],
        "T2": info["t2"],
        "Min Comm": info["min_comm"],
        "Max Comm": info["max_comm"],
    }


# How to get the row of a network from its name. Networks with the same row are averaged
LAYOUTS: Dict[str, Callable[[str], Dict[str, Any]]] = {
    "networks": _real_row,
    "synthetic": _synthetic_row,
    "lfr": _lfr_row,
}


def _method_values(
        df: pd.DataFrame,
        metric: str,
        row_of: Callable[[str], Dict[str, Any]],
        drop_incomplete: Optional[str],
) -> pd.DataFrame:
    """Return the values of the metric: a column for each method, and a row for each output of *row_of*."""
    rows = pd.DataFrame([row_of(network) for network in df["network"]], index=df.index)
    methods = df["heuristic"].map(get_short_name).replace(replace_labels).rename("Method")
    values = pd.concat([rows, methods, df[metric]], axis="columns").pivot_table(
        index=list(rows.columns), columns="Method", values=metric, aggfunc="mean",
    )
    if drop_incomplete is not None:
        values = values.dropna(axis={"networks": "index", "methods": "columns"}[drop_incomplete])
    if values.empty:
        raise ValueError("No network has the results of all the methods")

    return values


def make_table(
        df: pd.DataFrame,
        metric: str = "r_auc",
        layout: str = "networks",
        descending: bool = False,
        drop_incomplete: Optional[str] = None,
        best_known: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Return the table: a row for each network, or group of networks, and a column for each method.

    Args:
        df: Output of :func:`~network_dismantling.plot.select_runs`.
        metric: Column to compare.
        layout: One of :data:`LAYOUTS`.
        descending: Whether the highest value is the best.
        drop_incomplete: Leave out the ``networks``, or the ``methods``, without some of the results.
        best_known: The value of each network that has 100, instead of that of the best method. See
            :func:`~network_dismantling.best_known.best_known_values`.

    Raises:
        ValueError: If the name of a network cannot be read, or nothing is left.
    """
    table = _method_values(df, metric, LAYOUTS[layout], drop_incomplete)
    if best_known is not None:
        rows = pd.DataFrame([LAYOUTS[layout](network) for network in best_known.index], index=best_known.index)
        best_known = best_known.groupby([rows[name] for name in rows.columns]).mean().reindex(table.index)
    table = 100 * relative_to_best(table, descending, best_known)
    average = table.mean(axis="index")
    table = table[_by_reinsertion(average.sort_values(ascending=not descending).index)]

    label = ("Average", *[""] * (table.index.nlevels - 1))
    table.loc[label if len(label) > 1 else label[0], :] = average

    return table.round(1)


def make_statistics(
        df: pd.DataFrame,
        metric: str = "r_auc",
        descending: bool = False,
        drop_incomplete: Optional[str] = None,
        fixed: Optional[pd.DataFrame] = None,
        best_known: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Return the statistics of the methods, one for each row.

    They are those of :func:`~network_dismantling.comparison.compare_methods`.

    Args:
        df: Runs to compare, one for each method and network.
        metric: Column to compare.
        descending: Whether the highest value is the best.
        drop_incomplete: Leave out the ``networks``, or the ``methods``, without some of the results.
        fixed: Output of :func:`~network_dismantling.comparison.fixed_candidates`, for one more column.
        best_known: As in :func:`make_table`.

    Raises:
        ValueError: If results are missing, or are not enough.
    """
    # The domain of a network is found with its original name, and not with that of the tables
    values, fixed_values = (
        None if runs is None else _method_values(runs, metric, lambda network: {"Network": network}, drop_incomplete)
        for runs in (df, fixed)
    )

    return compare_methods(values, descending, fixed_values, best_known).round(1)


def _by_reinsertion(methods: Sequence[str]) -> List[str]:
    """Put the methods with a reinsertion after the others."""
    includes_reinsertion = {variant.short_name: variant.includes_reinsertion for variant in all_variants()}

    # Renamed labels (see replace_labels) are not in the registry
    return sorted(methods, key=lambda method: includes_reinsertion.get(method, "+R" in method))


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = make_parser(__doc__, prog)
    add_results_arguments(parser)
    parser.add_argument("--layout", choices=LAYOUTS, default="networks",
                        help="A row for each network, for each model of synthetic networks, or for each set of "
                             "parameters of the LFR model (default: %(default)s)")
    parser.add_argument("--statistics", action="store_true",
                        help="Average ranks with confidence intervals and tests, instead of the values of each network")
    parser.add_argument("--fixed-parameters", action="store_true",
                        help="For the methods that are the best of a grid, as GDM: on each network, use the parameters "
                             "that are the best on the others, instead of the best ones for it")
    parser.add_argument("--best-known", type=results_directory, nargs="+", metavar="DIR",
                        help="Compare with the best results in these directories, instead of the best of the methods. "
                             "Those of 'ndbench best', or any other")
    parser.add_argument("--drop-incomplete", choices=["networks", "methods"],
                        help="Leave out the networks, or the methods, without some of the results")
    parser.add_argument("--pivot", action="store_true", help="The methods on the rows")
    parser.add_argument("-o", "--output", type=Path, metavar="DIR", help="Also save the table, as CSV and LaTeX files")
    add_verbosity_argument(parser)
    args = parser.parse_args(argv)
    setup_logging(args.verbosity)
    if args.statistics and (args.layout != "networks" or args.pivot):
        parser.error("--statistics has its own layout: --layout and --pivot cannot be used with it")
    if args.best_known and args.descending:
        parser.error("--best-known is for metrics whose lowest value is the best, without --descending")

    try:
        candidates = select_runs(read_candidates(args.results), args.query)
        best_known = None
        if args.best_known:
            best_known = best_known_values(args.best_known, candidates, args.metric)
            candidates = candidates[candidates["network"].isin(best_known.index)]
        runs = best_candidates(candidates, args.metric, args.descending)
        fixed = None
        if args.fixed_parameters:
            runs = fixed_candidates(candidates, args.metric, args.descending)
        elif args.statistics and (candidates["candidate"] != candidates["heuristic"]).any():
            try:
                fixed = fixed_candidates(candidates, args.metric, args.descending)
            except ValueError as e:
                logger.warning(f"No ranks with fixed parameters: {e}")
        if args.statistics:
            table = make_statistics(runs, args.metric, args.descending, args.drop_incomplete, fixed, best_known)
        else:
            table = make_table(runs, args.metric, args.layout, args.descending, args.drop_incomplete, best_known)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))

    if args.statistics:
        logger.info("The methods that share a letter are not significantly different")
    else:
        for method, num_missing in table.isna().sum().items():
            if num_missing:
                logger.warning(f"{method} has no results for {num_missing} rows: its average is not comparable")
    if args.pivot:
        table = table.T
    print(table.to_string())

    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        name = f"{'statistics' if args.statistics else args.layout}_{args.metric}"
        if args.fixed_parameters:
            name += "_fixed"
        if args.best_known:
            name += "_best_known"
        table.to_csv(args.output / f"{name}.csv")
        table.to_latex(args.output / f"{name}.tex", float_format="%.1f", sparsify=True, na_rep="")


if __name__ == "__main__":
    main()
