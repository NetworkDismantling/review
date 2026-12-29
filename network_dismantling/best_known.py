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
"""Keep the best results known for each network, with the nodes that prove them.

The optimum can only be computed for small networks. For the others, the best result found so far says how far a
method is at least from it. Each record is a run with its nodes, so that anyone can check it.

The runs in the given results are compared with the records in the output directory, that is created if it does not
exist. There is a record for each network and threshold, both for the area under the curve (r_auc) and for the number
of removals (rem_num). The nodes of a new record are removed again from the network, and those that do not give the
stored sizes are rejected: the results of others can be used too. Only the given networks are considered, whatever the
name of their files is.

The old records are kept in the directory. The exit code is 1 if a run is rejected.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from graph_tool import Graph

from network_dismantling.common.cli_arguments import (
    DEFAULT_RESULTS,
    add_max_nodes_argument,
    add_network_arguments,
    make_parser,
    results_directory,
    selected_networks,
    setup_logging,
)
from network_dismantling.common.dataset_providers import load_network, network_name
from network_dismantling.common.evaluation import evaluate_removals
from network_dismantling.common.removal import Removal
from network_dismantling.common.static_dismantlers import component_sizes
from network_dismantling.common.storage.run_frame import read_candidates
from network_dismantling.common.storage.run_identity import network_hash
from network_dismantling.common.storage.run_store import RUN_SCHEMA, RunStore, removals_from_row

logger = logging.getLogger(__name__)

# The lowest is the best. With the same value, the other one decides
METRICS = ("r_auc", "rem_num")


class InvalidRun(ValueError):
    """The nodes of a run do not give the stored result. The message is the reason."""


def is_better(value: float, record: float) -> bool:
    """Say if a value is lower than another, and not only because of the rounding."""
    return value < record and not np.isclose(value, record, rtol=1e-9, atol=0)


def verified_run(network: Graph, row: Dict[str, Any]) -> Dict[str, Any]:
    """Remove the nodes of a run again, and return it with the metrics computed now, for :meth:`RunStore.append`.

    Args:
        network: The network of the run.
        row: All the columns of the run, as :meth:`RunStore.read` returns them.

    Raises:
        InvalidRun: If the nodes are not of the network, or the LCC has not the stored sizes or does not reach the
            target, or the stored metrics are other ones.
    """
    num_nodes = network.num_vertices()
    static_ids = network.vertex_properties["static_id"].a
    vertex_of = {static_id: vertex for vertex, static_id in enumerate(static_ids.tolist())}
    old_removals = removals_from_row(row)
    try:
        vertices = np.array([vertex_of[removal.node_id] for removal in old_removals], dtype=np.int64)
    except KeyError as e:
        raise InvalidRun(f"node {e} is not in the network") from None
    if len(np.unique(vertices)) != len(vertices):
        raise InvalidRun("some nodes are removed twice")
    if len(vertices) == 0:
        raise InvalidRun("there are no removals")

    others = np.setdiff1d(np.arange(num_nodes), vertices)
    lcc_sizes, slcc_sizes = (
        sizes[:len(vertices)].tolist() for sizes in component_sizes(network, np.concatenate([vertices, others]))
    )
    if lcc_sizes != [removal.lcc_size for removal in old_removals]:
        raise InvalidRun("the sizes of the LCC are not the stored ones")
    target = int(np.ceil(num_nodes * row["threshold"]))
    if lcc_sizes[-1] > target:
        raise InvalidRun(f"the LCC has {lcc_sizes[-1]} nodes at the end, more than the target {target}")

    removals = [
        Removal(removal.removal_num, removal.node_id, removal.prediction, lcc_size, slcc_size)
        for removal, lcc_size, slcc_size in zip(old_removals, lcc_sizes, slcc_sizes)
    ]
    metrics = evaluate_removals(removals)
    for metric in METRICS:
        if not np.isclose(metrics[metric], row[metric], rtol=1e-9, atol=0):
            raise InvalidRun(f"{metric} is {metrics[metric]}, and not {row[metric]}")

    # Missing values are None or NaN, according to the other rows
    run = {
        name: None if np.isscalar(value) and pd.isna(value) else value
        for name, value in row.items() if name != "run_id" and not name.startswith("removal_")
    }
    for name in ("parameters", "provenance"):
        run[name] = None if run[name] is None else json.loads(run[name])

    return {**run, "network_size": num_nodes, "removals": removals, **metrics}


def _read_run(paths: Iterable[Path], run_id: str, metric: str, value: float) -> Dict[str, Any]:
    """Read all the columns of a run, that may be in more than one store."""
    for path in paths:
        rows = RunStore(path).read(columns=RUN_SCHEMA.names, filter=pc.field("run_id") == run_id)
        rows = rows[rows[metric] == value]
        if not rows.empty:
            return rows.iloc[0].to_dict()

    raise FileNotFoundError(f"The run {run_id} is no longer in the results")


def _best(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    return runs.sort_values([metric, *(name for name in METRICS if name != metric)], kind="stable")


def update_records(
        results: Sequence[Path],
        network_paths: Iterable[Path],
        records: RunStore,
        max_nodes: Optional[int] = None,
) -> Tuple[pd.DataFrame, int]:
    """Add the runs that are better than the records, after checking them.

    Args:
        results: Directories of the results.
        network_paths: Files of the networks.
        records: Where the records are. It may not exist.
        max_nodes: Skip the networks with more nodes.

    Returns:
        The records of the networks, one for each row, and how many runs were rejected.

    Raises:
        FileNotFoundError: If there are no results in a directory.
    """
    runs = read_candidates(results)
    known = read_candidates(records.path) if records.path.is_dir() else runs.iloc[:0]
    left = set(runs["network_hash"])
    num_rejected = 0
    rows: List[Dict[str, Any]] = []
    for path in network_paths:
        network = load_network(path, logger=logger)
        if max_nodes is not None and network.num_vertices() > max_nodes:
            continue
        key = network_hash(network)
        if key not in left:
            # No results, or the same network in another file
            continue
        left.remove(key)

        added: Dict[str, Dict[str, Any]] = {}
        rejected = set()
        for threshold, of_threshold in runs[runs["network_hash"] == key].groupby("threshold"):
            old = known[(known["network_hash"] == key) & (known["threshold"] == threshold)]
            for metric in METRICS:
                record = None if old.empty else _best(old, metric).iloc[0]
                outcome = "unchanged"
                for _, run in _best(of_threshold, metric).iterrows():
                    if record is not None and not is_better(run[metric], record[metric]):
                        break
                    if run["run_id"] in rejected:
                        continue
                    if run["run_id"] not in added:
                        if (known["run_id"] == run["run_id"]).any():
                            logger.warning(f"{run['candidate']} on {path.name} is better than the run with the same ID "
                                           f"in {records.path}, that cannot be replaced: it is ignored")
                            continue
                        try:
                            row = _read_run(results, run["run_id"], metric, run[metric])
                            added[run["run_id"]] = verified_run(network, row)
                        except InvalidRun as e:
                            logger.error(f"{run['candidate']} on {path.name} rejected: {e}")
                            rejected.add(run["run_id"])
                            continue
                    outcome = "new" if record is None else "improved"
                    record = run
                    break
                if record is not None:
                    rows.append({
                        "Network": network_name(path), "Nodes": network.num_vertices(), "Threshold": threshold,
                        "Metric": metric, "Value": record[metric], "Record": outcome, "Method": record["candidate"],
                    })
        # A network at a time: if it is interrupted, the others are already there
        records.append(added.values())
        num_rejected += len(rejected)

    if left:
        logger.warning(f"The results of {len(left)} networks are ignored, because these are not among the given ones")

    return pd.DataFrame(rows), num_rejected


def best_known_values(
        paths: Union[Path, Sequence[Path]],
        df: pd.DataFrame,
        metric: str,
) -> pd.Series:
    """Return the best value known for the networks of some runs, by name. Those without a record are missing.

    Args:
        paths: Directories of the records, or of any results.
        df: The runs, with the same threshold.
        metric: One of :data:`METRICS`.

    Raises:
        FileNotFoundError: If there are no results in a directory.
        ValueError: If the metric is another one, or there are no records for any network.
    """
    if metric not in METRICS:
        raise ValueError(f"There are records only for {' and '.join(METRICS)}, and not for {metric}")
    records = read_candidates(paths).groupby(["network_hash", "threshold"])[metric].min().rename("record")
    networks = df.groupby(["network", "network_hash", "threshold"], as_index=False)[metric].min()
    networks = networks.join(records, on=["network_hash", "threshold"])

    missing = networks.loc[networks["record"].isna(), "network"].tolist()
    if len(missing) == len(networks):
        raise ValueError("There are no records for these networks and this threshold")
    if missing:
        logger.warning(f"No records, left out: {', '.join(missing)}")
        networks = networks[~networks["network"].isin(missing)]
    beaten = [row.network for row in networks.itertuples() if is_better(getattr(row, metric), row.record)]
    if beaten:
        logger.warning(f"Some of these runs are better than the records, and are below 100: {', '.join(beaten)}. "
                       f"'ndbench best' adds them")

    return networks.groupby("network")["record"].mean()


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = make_parser(__doc__, prog)
    parser.add_argument("-r", "--results", type=results_directory, nargs="+", default=[DEFAULT_RESULTS], metavar="DIR",
                        help=f"Directories of the results (default: {DEFAULT_RESULTS})")
    add_network_arguments(parser)
    add_max_nodes_argument(parser)
    parser.add_argument("-o", "--output", type=results_directory, required=True, metavar="DIR",
                        help="Directory of the records")
    args = parser.parse_args(argv)
    setup_logging()

    try:
        table, num_rejected = update_records(
            args.results, selected_networks(parser, args), RunStore(args.output), args.max_nodes,
        )
    except FileNotFoundError as e:
        parser.error(str(e))
    if table.empty:
        logger.warning("There are no results for these networks")
    else:
        print(table.to_string(index=False, float_format="{:.10g}".format))
        counts = table["Record"].value_counts()
        logger.info(f"Records: {', '.join(f'{number} {outcome}' for outcome, number in counts.items())}")
    if num_rejected:
        logger.error(f"{num_rejected} runs were rejected")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
