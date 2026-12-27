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
"""Import the CSV and Parquet files of the previous versions, those of GDM and CoreGDM included.

The old files do not say which network was dismantled, only its name. For this reason the networks are
needed too: the nodes of every run are removed again, and the run is imported only if the LCC has the
recorded sizes. Runs already in the store are kept as they are, and the old files are only read.

Most old files do not say the threshold either. Make sure that it is the right one: the removals after
the target are dropped, as the dismantlers do.

An imported run counts as done, and will not be repeated in the same store. To compare old and new
results, import the old ones in a store of their own.
"""
import argparse
import logging
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from graph_tool import Graph

from network_dismantling.common.dataset_providers import list_files, load_single_network
from network_dismantling.common.evaluation import evaluate_removals
from network_dismantling.common.reinsertion import NO_REINSERTION, num_neighbors
from network_dismantling.common.removal import Removal
from network_dismantling.common.static_dismantlers import component_sizes
from network_dismantling.common.storage.run_identity import make_run_id, network_hash
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.GDM.model_files import ModelConfig
from network_dismantling.registry import dismantling_methods, find_variant, format_key

# Names that are not in the registry, or that now mean something else
LEGACY_NAMES = {
    **{f"collective_influence_ell{level}": f"CollectiveInfluenceL{level}" for level in (1, 2, 3)},
    # The seed was that of the default random engine of the compiler, which was used before std::mt19937
    "GND": "GND:seed=1",
    "GNDR": "GND:seed=1+smallest_component:order=degree:target=threshold:ties=index",
    # The default seed of rand(). The rounding depended on the processor: with fused multiply-add the removals
    # are the same as those of the current method
    "MS": "MS:seed=1",
    "MSR": "MSR:seed=1",
}
# Parameters whose value was not saved. The runs are stored without them, and do not count as those of the
# current method. The seed of Explosive Immunization was the time at which it was run
UNKNOWN_PARAMETERS = {"ExplosiveImmunization": {"seed"}}

# Every run has all its removals: a few of them can be large
ROWS_AT_A_TIME = 32
NETWORKS_IN_MEMORY = 4

_REMOVAL_FIELDS = ("removal_num", "id", "prediction", "lcc_size", "slcc_size")
_NUMPY_SCALAR = re.compile(r"np\.\w+\(([^()]*)\)")
_BRACKETS = str.maketrans("", "", "[]() \n")
_THRESHOLD_FOLDER = re.compile(r"T_(0?\.\d+)")


class RejectedRun(ValueError):
    """A run that cannot be imported. The message is the reason."""


@dataclass(frozen=True)
class OldRun:
    """What a row of an old file says about a run."""

    network: str
    method: str
    parameters: Mapping[str, Any]
    threshold: float
    # Reinsertion method and its parameters, except the removal order that is not written in the files
    reinsertion: Optional[Tuple[str, Mapping[str, Any]]]

    # As it is in the file, see `parse_removals`
    removals: Any
    prediction_time: Optional[float]
    dismantle_time: Optional[float]


@dataclass(frozen=True)
class LoadedNetwork:
    graph: Graph
    hash: str
    vertex_of: Mapping[int, int]


def parse_removals(value: Any) -> np.ndarray:
    """Return an array with a row for each removal: number, node, score, sizes of the LCC and of the SLCC.

    Args:
        value: Text of a list of tuples (CSV files), or a sequence of mappings (Parquet files).
    """
    if isinstance(value, str):
        numbers = _NUMPY_SCALAR.sub(r"\1", value).translate(_BRACKETS).rstrip(",")
        flat = np.array(numbers.split(",") if numbers else [], dtype=float)
    elif value is None or np.isscalar(value):
        raise RejectedRun("there are no removals")
    else:
        flat = np.array([[removal[name] for name in _REMOVAL_FIELDS] for removal in value], dtype=float).ravel()

    if len(flat) == 0 or len(flat) % len(_REMOVAL_FIELDS) != 0:
        raise RejectedRun("the removals are missing or incomplete")

    return flat.reshape(-1, len(_REMOVAL_FIELDS))


def _layer_sizes(text: Any) -> Tuple[int, ...]:
    """Parse a column of the files of GDM, e.g. ``"10,10,"``."""
    return tuple(int(size) for size in str(text).split(",") if size)


def _model_parameters(row: Mapping[str, Any]) -> Dict[str, Any]:
    return ModelConfig(
        conv_layers=_layer_sizes(row["conv_layers"]),
        heads=_layer_sizes(row["heads"]),
        # The last one always has size 1
        fc_layers=_layer_sizes(row["fc_layers"])[:-1],
        features=tuple(row["features"].split(",")),
        seed=int(row["model_seed"]),
        learning_rate=float(row["learning_rate"]),
        weight_decay=float(row["weight_decay"]),
        num_epochs=int(row["num_epochs"]),
    ).parameters


def _identify(row: Mapping[str, Any], path: Path) -> Tuple[str, Dict[str, Any], Optional[Tuple[str, Dict[str, Any]]]]:
    """Return the method of a row, its parameters, and the reinsertion with its own."""
    if "conv_layers" in row:
        # Files of GDM and CoreGDM: the method is only in the name of the file
        is_reinserted = "_reinserted" in path.name
        if "_CORE" in path.name:
            name = "CoreGDM" if is_reinserted else f"CoreGDM+{NO_REINSERTION}"
        else:
            name = "GDMR" if is_reinserted else "GDM"
        try:
            model = _model_parameters(row)
        except (KeyError, ValueError) as e:
            raise RejectedRun(f"the description of the model is not valid: {e}") from None
    else:
        name = LEGACY_NAMES.get(row["heuristic"], row["heuristic"])
        if str(row.get("static")) == "False" and f"{name}_dynamic" in dismantling_methods:
            # Same name as the method whose scores are computed only once
            name = f"{name}_dynamic"
        model = {}

    try:
        variant = find_variant(name)
    except KeyError:
        raise RejectedRun(f"{name} is not a known method") from None

    # Of GDM and CoreGDM, only the best run was sometimes saved, without its model
    parameters = {**variant.parameters, **model}
    for unknown in UNKNOWN_PARAMETERS.get(variant.method.key, ()):
        del parameters[unknown]
    if variant.reinsertion is None:
        return variant.method.key, parameters, None

    reinsertion_parameters = {
        key: value for key, value in variant.reinsertion.parameters.items() if key != "order"
    }

    return variant.method.key, parameters, (variant.reinsertion.method.key, reinsertion_parameters)


def _optional_time(value: Any) -> Optional[float]:
    return None if value is None or pd.isna(value) else float(value)


def parse_row(row: Mapping[str, Any], path: Path, threshold: Optional[float]) -> OldRun:
    """Convert a row of an old file.

    Args:
        row: The row.
        path: The file. Its name and its folder complete the information.
        threshold: Used if it is neither in the row nor in the folder, e.g. ``T_0.1``.

    Raises:
        RejectedRun: If something is missing or unknown.
    """
    method, parameters, reinsertion = _identify(row, path)

    if _optional_time(row.get("threshold")) is not None:
        threshold = row["threshold"]
    elif (match := _THRESHOLD_FOLDER.fullmatch(path.resolve().parent.name)) is not None:
        threshold = match[1]
    elif threshold is None:
        raise RejectedRun("the threshold is unknown, use --threshold")

    return OldRun(
        network=str(row["network"]),
        method=method,
        parameters=parameters,
        threshold=float(threshold),
        reinsertion=reinsertion,
        removals=row["removals"],
        prediction_time=_optional_time(row.get("prediction_time")),
        dismantle_time=_optional_time(row.get("dismantle_time")),
    )


def read_rows(path: Path) -> Iterator[List[Dict[str, Any]]]:
    """Read some rows at a time. Files that do not contain runs with their removals give none."""
    if path.suffix == ".parquet":
        file = pq.ParquetFile(path)
        if {"network", "removals"} <= set(file.schema_arrow.names):
            for batch in file.iter_batches(batch_size=ROWS_AT_A_TIME):
                yield batch.to_pylist()
        return

    try:
        columns = pd.read_csv(path, nrows=0).columns
    except pd.errors.EmptyDataError:
        return
    if {"network", "removals"} <= set(columns):
        for chunk in pd.read_csv(path, chunksize=ROWS_AT_A_TIME, dtype={"network": str}):
            yield chunk.to_dict("records")


def removal_order(network: Graph, removed: np.ndarray, source: Optional[np.ndarray]) -> Tuple[str, bool]:
    """Find how the nodes left by a reinsertion were ordered. See :func:`.reinsertion.removal_scores`.

    The previous versions kept the original order at first, and then sorted by degree.

    Args:
        network: The network.
        removed: Vertices that were removed, by descending score.
        source: Vertices removed by the run without reinsertion, in order, if there is one.

    Returns:
        The order, and if *source* can be the run before the reinsertion. It is not if the method is
        random and was run again.
    """
    is_by_degree = bool((np.diff(num_neighbors(network)[removed]) <= 0).all())
    if source is not None:
        position = np.full(network.num_vertices(), -1)
        position[source] = np.arange(len(source))
        if (position[removed] >= 0).all():
            if (np.diff(position[removed]) > 0).all():
                return "original", True
            if is_by_degree:
                return "degree", True

    return "degree" if is_by_degree else "original", False


@dataclass(frozen=True)
class VerifiedRun:
    """A run whose nodes were removed again from the network."""

    vertices: np.ndarray
    # With the sizes as they are computed today, until the target is reached
    removals: List[Removal]
    # Some methods, like Collective Influence, went on after the target. The dismantlers stop there
    removals_after_target: int
    # Some methods computed the SLCC in another way
    is_same_slcc: bool


def verify_removals(run: OldRun, network: LoadedNetwork) -> VerifiedRun:
    """Remove the nodes of a run again, and compare the sizes of the LCC.

    Raises:
        RejectedRun: If the run is not a dismantling of this network with this threshold.
    """
    recorded = parse_removals(run.removals)
    node_ids = recorded[:, 1].astype(np.int64).tolist()
    try:
        vertices = np.array([network.vertex_of[node_id] for node_id in node_ids], dtype=np.int64)
    except KeyError as e:
        raise RejectedRun(f"node {e} is not in the network") from None

    num_nodes = network.graph.num_vertices()
    is_left = np.ones(num_nodes, dtype=bool)
    is_left[vertices] = False
    if is_left.sum() != num_nodes - len(vertices):
        raise RejectedRun("some nodes are removed twice")

    lcc_sizes, slcc_sizes = (
        sizes[:len(vertices)]
        for sizes in component_sizes(network.graph, np.concatenate([vertices, np.flatnonzero(is_left)]))
    )

    def is_equal(sizes: np.ndarray, old_sizes: np.ndarray) -> bool:
        # The files with fractions and those with the number of nodes cannot be told apart by name
        return any(np.allclose(old_sizes * scale, sizes, rtol=0, atol=0.01) for scale in (1, num_nodes))

    if not is_equal(lcc_sizes, recorded[:, 3]):
        raise RejectedRun("the sizes of the LCC are not the recorded ones: the network may be another one")

    stop_condition = int(np.ceil(num_nodes * run.threshold))
    if lcc_sizes[-1] > stop_condition:
        raise RejectedRun(f"the LCC has {lcc_sizes[-1]} nodes at the end, more than the target {stop_condition}")
    num_removals = int(np.argmax(lcc_sizes <= stop_condition)) + 1

    removals = [
        Removal(*removal) for removal in zip(
            range(1, num_removals + 1),
            node_ids,
            recorded[:, 2].tolist(),
            lcc_sizes.tolist(),
            slcc_sizes.tolist(),
        )
    ]

    return VerifiedRun(
        vertices=vertices[:num_removals],
        removals=removals,
        removals_after_target=len(vertices) - num_removals,
        is_same_slcc=is_equal(slcc_sizes, recorded[:, 4]),
    )


class Importer:
    """Import old files in a store.

    Args:
        network_files: Files of the networks.
        store: Where the runs are stored.
        threshold: See :func:`parse_row`.
        logger: Logger.

    Attributes:
        counts: How many runs were ``imported``, ``already stored`` or ``rejected``. Among the imported
            ones, how many were ``cut at the target``, because they went on after it, and how many are
            ``with a different SLCC``.
    """

    def __init__(self, network_files: Iterable[Path], store: RunStore, threshold: Optional[float] = None,
                 logger: logging.Logger = logging.getLogger("dummy")):
        # Different networks may have the same name: only one of them agrees with the removals
        self.network_files: Dict[str, List[Path]] = {}
        for path in network_files:
            self.network_files.setdefault(path.stem, []).append(path)

        self.store = store
        self.threshold = threshold
        self.logger = logger
        self.counts: Counter = Counter()

        self._stored_ids = store.completed_run_ids()
        # Vertices removed by the runs without reinsertion, that those with it need
        self._removed: Dict[str, np.ndarray] = {}
        self._load_network = lru_cache(maxsize=NETWORKS_IN_MEMORY)(self._load_network)

    def _load_network(self, path: Path) -> LoadedNetwork:
        graph = load_single_network(path.stem, path, logger=self.logger)
        static_id = graph.vertex_properties["static_id"].a.tolist()

        return LoadedNetwork(graph, network_hash(graph), {node_id: vertex for vertex, node_id in enumerate(static_id)})

    def _verify(self, run: OldRun) -> Tuple[LoadedNetwork, VerifiedRun]:
        """Find the network of a run, and verify it."""
        error = RejectedRun("the network was not found")
        for path in self.network_files.get(run.network, []):
            network = self._load_network(path)
            try:
                return network, verify_removals(run, network)
            except RejectedRun as e:
                error = e

        raise error

    def import_files(self, paths: Sequence[Path]) -> None:
        """Import the runs without reinsertion first: they are needed to check the others."""
        for with_reinsertion in (False, True):
            for path in paths:
                has_rows = False
                for rows in read_rows(path):
                    has_rows = True
                    self._import_rows(rows, path, with_reinsertion)
                if not has_rows and not with_reinsertion:
                    self.logger.warning(f"{path} contains no runs with their removals")

        self.store.compact()

    def _import_rows(self, rows: Iterable[Mapping[str, Any]], path: Path, with_reinsertion: bool) -> None:
        records = []
        for row in rows:
            try:
                run = parse_row(row, path, self.threshold)
            except RejectedRun as e:
                # Every file is read twice, but this has to be reported once
                if not with_reinsertion:
                    self._reject(row, path, e)
                continue
            if (run.reinsertion is not None) != with_reinsertion:
                continue

            try:
                record = self._make_record(run, path)
            except RejectedRun as e:
                self._reject(row, path, e)
                continue
            if record is None:
                self.counts["already stored"] += 1
            else:
                records.append(record)
                self.counts["imported"] += 1

        self.store.append(records)

    def _reject(self, row: Mapping[str, Any], path: Path, reason: RejectedRun) -> None:
        self.counts["rejected"] += 1
        self.logger.error(f"{path.name}: {row.get('heuristic', 'model')} on {row['network']} rejected, {reason}")

    def _make_record(self, run: OldRun, path: Path) -> Optional[Dict[str, Any]]:
        """Return the run for the store, or None if it is already there."""
        network, verified = self._verify(run)

        def run_id_of(reinsertion_key: Optional[str]) -> str:
            return make_run_id(network.hash, run.method, run.threshold, run.parameters, reinsertion_key)

        method = dismantling_methods[run.method]
        # The key of the run without a reinsertion
        reinsertion_key = None if method.reinsertion is None else NO_REINSERTION
        source_id = None
        if run.reinsertion is not None:
            source = None
            if set(method.best_of) <= set(run.parameters):
                source_id = run_id_of(None)
                source = self._removed_by(source_id, network)
            scores = np.array([removal.prediction for removal in verified.removals])
            by_score = verified.vertices[np.argsort(-scores, kind="stable")]
            order, is_source = removal_order(network.graph, by_score, source)
            name, parameters = run.reinsertion
            reinsertion_key = format_key(name, {**parameters, "order": order})
            source_id = source_id if is_source else None

        run_id = run_id_of(reinsertion_key)
        if run_id in self._stored_ids:
            return None

        self._stored_ids.add(run_id)
        if run.reinsertion is None:
            self._removed[run_id] = verified.vertices
        provenance = {"imported_from": path.name}
        if not verified.is_same_slcc:
            self.counts["with a different SLCC"] += 1
        if verified.removals_after_target:
            self.counts["cut at the target"] += 1
            provenance["removals_after_target"] = verified.removals_after_target

        return {
            "network": run.network,
            "network_hash": network.hash,
            "network_size": network.graph.num_vertices(),
            "method": run.method,
            "threshold": run.threshold,
            "parameters": run.parameters,
            "reinsertion": reinsertion_key,
            "removals": verified.removals,
            **evaluate_removals(verified.removals),
            "prediction_time": run.prediction_time,
            "dismantle_time": run.dismantle_time,
            "source_run_id": source_id,
            "provenance": provenance,
        }

    def _removed_by(self, run_id: Optional[str], network: LoadedNetwork) -> Optional[np.ndarray]:
        """Return the vertices removed by a run, or None if it is not in the store."""
        if run_id not in self._stored_ids:
            return None
        if run_id not in self._removed:
            rows = self.store.read(columns=["removal_ids"], filter=pc.field("run_id") == run_id)
            self._removed[run_id] = np.array(
                [network.vertex_of[node_id] for node_id in rows["removal_ids"].iloc[0]], dtype=np.int64
            )

        return self._removed[run_id]


def main(args: argparse.Namespace, logger: logging.Logger = logging.getLogger("dummy")) -> Counter:
    """Import the files and return how many runs were imported or not. See :attr:`Importer.counts`."""
    importer = Importer(list_files(args.location), RunStore(args.output), args.threshold, logger)
    importer.import_files(args.file)
    outcomes = ("imported", "cut at the target", "with a different SLCC", "already stored", "rejected")
    logger.info(f"Runs: {', '.join(f'{importer.counts[outcome]} {outcome}' for outcome in outcomes)}")

    return importer.counts


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s :: %(levelname)-8s :: %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-f", "--file", type=Path, required=True, nargs="+", help="Old CSV or Parquet files")
    parser.add_argument("-l", "--location", type=Path, required=True, nargs="+",
                        help="Directories of the networks, whose files have the names written in the results")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Directory where the results are stored")
    parser.add_argument("-t", "--threshold", type=float,
                        help="Target size of the LCC, as a fraction of the network, if it is neither in the file "
                             "nor in the name of its folder")

    args = parser.parse_args()
    for path in args.file:
        if not path.is_file():
            parser.error(f"{path} is not a file.")
    if args.output.is_file():
        parser.error(f"{args.output} is not a directory.")

    counts = main(args, logger=logging.getLogger(__name__))
    if counts["rejected"]:
        raise SystemExit(1)
