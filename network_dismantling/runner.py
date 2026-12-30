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
"""Run a grid of methods on many networks, in parallel, and store the results.

The unit of work is a run, i.e. a variant on a network. One process, the one that calls :func:`run_grid`,
decides what to run and is the only one that writes the results. The runs are made by other processes, so
that the methods need to know nothing about parallelism: if one crashes, or takes too long, only that run is
lost. From Python, with one job and no time limit there are no other processes, which is easier to debug. The
command line always uses them: a signal, e.g. Ctrl-C, is only handled when a compiled function returns, that may take
hours.

A run that depends on another one, e.g. a reinsertion, starts when that one ends and receives its removals.

Each run uses one thread, unless more are requested. The libraries would otherwise use all the processors:
the runs would slow down each other, the times would not be comparable, and the results could depend on the
computer, because more threads add the numbers in another order and the rounding may swap nodes with nearly
the same score.
"""
import logging
import multiprocessing
import os
import threading
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from logging.handlers import QueueHandler, QueueListener
from multiprocessing.managers import SyncManager
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from deadpool import Deadpool, ProcessError
from graph_tool import Graph
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from network_dismantling.common.dataset_providers import load_network, network_name
from network_dismantling.common.removal import normalize_removals
from network_dismantling.common.storage.run_identity import (
    DEFAULT_PROVENANCE_PACKAGES,
    collect_provenance,
    make_run_id,
    network_hash,
)
from network_dismantling.common.storage.run_store import CorruptPartError, RunStore
from network_dismantling.registry import MethodVariant, find_variant

_logger = logging.getLogger(__name__)

# Every run is stored in a file of its own. Merge them only when they are enough to slow down reading.
MIN_PARTS_TO_COMPACT = 100


@dataclass(frozen=True)
class NetworkFile:
    """A network, without its content."""

    path: Path
    hash: str
    num_nodes: int

    @property
    def name(self) -> str:
        return network_name(self.path)

    def run_id(self, variant: MethodVariant, threshold: float) -> str:
        """Return the ID of the run of a variant on this network."""
        return make_run_id(
            network_hash=self.hash,
            method=variant.method.key,
            threshold=threshold,
            parameters=variant.parameters,
            reinsertion=variant.reinsertion_key,
        )


@dataclass(frozen=True)
class SourceRun:
    """What a run needs to know of the one that it depends on."""

    run_id: str
    removals: np.ndarray  # Static IDs of the nodes, in order
    lcc_size: int  # After the last removal


@dataclass(frozen=True)
class Failure:
    """A run that was not made. If the network could not be read, there is no variant."""

    network: str
    variant: Optional[str]
    reason: str

    def __str__(self) -> str:
        return f"{self.variant or 'all the methods'} on {self.network}: {self.reason}"


# --- What the worker processes do ---


@lru_cache(maxsize=1)
def _load(path: Path, modified_at: int) -> Tuple[Graph, NetworkFile]:
    """Load a network. The last one is kept, since it is likely to be needed by the next run too."""
    network = load_network(path, logger=_logger)
    network_id = network_hash(network)
    network.graph_properties["network_hash"] = network.new_graph_property("string", network_id)

    return network, NetworkFile(path, network_id, network.num_vertices())


def read_network_file(path: Path) -> NetworkFile:
    """Load a network, and return what identifies it."""
    return _load(path, path.stat().st_mtime_ns)[1]


def dismantle(
        network_file: NetworkFile,
        variant: Union[MethodVariant, str],
        threshold: float,
        source: Optional[SourceRun] = None,
        num_threads: int = 1,
        jobs: int = 1,
) -> Dict[str, Any]:
    """Run a variant on a network and return the record for the :class:`RunStore`.

    Args:
        network_file: The network.
        variant: The variant, or its key.
        threshold: Target size of the LCC, as a fraction of the network size.
        source: Run on which the variant depends, if any.
        num_threads: Threads that the run can use.
        jobs: Number of runs made at the same time. It is only recorded, because it may affect the times.

    Raises:
        RuntimeError: If the file of the network has changed.
    """
    if isinstance(variant, str):
        variant = find_variant(variant)
    network, current = _load(network_file.path, network_file.path.stat().st_mtime_ns)
    if current.hash != network_file.hash:
        raise RuntimeError(f"{network_file.path} was modified")

    with threadpool_limits(num_threads):
        output = variant.run(
            # The methods may modify the network
            network=network.copy(),
            stop_condition=int(np.ceil(network_file.num_nodes * threshold)),
            dependency_removals=None if source is None else source.removals,
            dependency_lcc_size=None if source is None else source.lcc_size,
            logger=_logger,
            network_name=network_file.name,
            threshold=threshold,
            num_threads=num_threads,
        )

    packages = sorted({*DEFAULT_PROVENANCE_PACKAGES, *variant.method.required_imports})

    return make_run_record(
        output,
        logger=_logger,
        network=network_file.name,
        network_hash=network_file.hash,
        network_size=network_file.num_nodes,
        method=variant.method.key,
        threshold=threshold,
        parameters=dict(variant.parameters),
        reinsertion=variant.reinsertion_key,
        source_run_id=None if source is None else source.run_id,
        provenance={
            **collect_provenance(packages),
            "lcc_only": variant.method.lcc_only,
            "threads": num_threads,
            "jobs": jobs,
        },
    )


def _optional(value, cast: Callable):
    """Convert a value that may be missing, e.g. a time that a method does not measure."""
    return None if value is None or pd.isna(value) else cast(value)


def make_run_record(run: Union[Mapping, pd.DataFrame],
                    logger: logging.Logger = logging.getLogger("dummy"),
                    **identity,
                    ) -> Dict[str, Any]:
    """Convert the output of a dismantling method to a run of the :class:`RunStore`.

    Args:
        run: Output of the method. If it is a DataFrame, the rows are equivalent best runs.
        logger: Logger.
        **identity: Other fields of the run, e.g. network, method and threshold.
    """
    if isinstance(run, pd.DataFrame):
        if run.empty:
            raise RuntimeError("The method returned no runs")
        if len(run) > 1:
            logger.info(f"{len(run)} runs are equally good, keeping the first")
        run = run.iloc[0]

    return {
        **identity,
        "removals": normalize_removals(run["removals"]),
        "r_auc": float(run["r_auc"]),
        "rem_num": int(run["rem_num"]),
        "slcc_peak_at": int(run["slcc_peak_at"]),
        "lcc_size_at_peak": int(run["lcc_size_at_peak"]),
        "slcc_size_at_peak": int(run["slcc_size_at_peak"]),
        "prediction_time": _optional(run.get("prediction_time"), float),
        "dismantle_time": _optional(run.get("dismantle_time"), float),
    }


# --- Where they do it ---


class _SameProcess:
    """An executor that does the work immediately."""

    @staticmethod
    def submit(function: Callable, *args) -> Future:
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as e:
            future.set_exception(e)

        return future


class _Workers:
    """An executor with a time limit for each task."""

    def __init__(self, pool: Deadpool, timeout: Optional[float]):
        self._pool = pool
        self._timeout = timeout

    def submit(self, function: Callable, *args) -> Future:
        # The methods are found by name: the decorated functions cannot be sent to another process
        args = [arg.key if isinstance(arg, MethodVariant) else arg for arg in args]

        return self._pool.submit(function, *args, deadpool_timeout=self._timeout)


class _ForwardingHandler(logging.Handler):
    """Handle the messages of the other processes as if they were of this one."""

    def emit(self, record: logging.LogRecord) -> None:
        logging.getLogger(record.name).handle(record)


def _end_with_the_parent() -> None:
    """End this process as soon as the one that started it does, even if it was killed."""
    parent = multiprocessing.parent_process()

    def wait_for_it() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=wait_for_it, daemon=True).start()


def _initialize_worker(log_queue, level: int) -> None:
    _end_with_the_parent()
    # Without a formatter: the main process has its own
    logging.getLogger().addHandler(QueueHandler(log_queue))
    logging.getLogger("network_dismantling").setLevel(level)


@contextmanager
def _open_executor(
        jobs: int, timeout: Optional[float], separate_processes: bool = False,
) -> Iterator[Union[_SameProcess, _Workers]]:
    if jobs == 1 and timeout is None and not separate_processes:
        yield _SameProcess()
        return

    # Not "fork": it copies the locks of the threads of the libraries, which may then wait forever
    context = multiprocessing.get_context("spawn")
    # The queue is in a process of its own, because a worker may be killed while it writes in it
    manager = SyncManager(ctx=context)
    manager.start(_end_with_the_parent)
    with manager:
        log_queue = manager.Queue()
        pool = Deadpool(
            max_workers=jobs,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(log_queue, _logger.getEffectiveLevel()),
            # On errors, e.g. Ctrl-C, stop the runs instead of waiting for them. Otherwise there are none left
            shutdown_wait=False,
            shutdown_cancel_futures=True,
        )
        with QueueListener(log_queue, _ForwardingHandler()), pool:
            yield _Workers(pool, timeout)


# --- What the main process does ---


@dataclass(frozen=True)
class _Run:
    network: NetworkFile
    variant: MethodVariant
    run_id: str

    def __str__(self) -> str:
        return f"{self.variant.short_key} on {self.network.name}"


def accepts(variant: MethodVariant, network: NetworkFile) -> bool:
    """Return whether the network is small enough for the method."""
    return variant.method.max_nodes is None or network.num_nodes <= variant.method.max_nodes


def read_source_runs(run_ids: Iterable[str], stores: Sequence[RunStore]) -> Dict[str, SourceRun]:
    """Return the runs with these IDs that are in the stores."""
    missing = set(run_ids)
    sources = {}
    for store in stores:
        if not missing:
            break
        rows = store.read(
            columns=["run_id", "removal_ids", "removal_lcc_sizes"],
            filter=pc.field("run_id").isin(sorted(missing)),
            skip_corrupt=True,
        )
        for run_id, removals, lcc_sizes in rows.itertuples(index=False):
            sources[run_id] = SourceRun(run_id, removals, int(lcc_sizes[-1]))
        missing -= sources.keys()

    return sources


class _Grid:
    """State of :func:`run_grid`."""

    def __init__(
            self,
            variants: Sequence[MethodVariant],
            threshold: float,
            output_store: RunStore,
            input_stores: Sequence[RunStore],
            max_nodes: Optional[int],
            executor: Union[_SameProcess, _Workers],
            jobs: int,
            num_threads: int,
            progress: tqdm,
    ):
        self.failures: List[Failure] = []

        self._variants = variants
        self._threshold = threshold
        self._output_store = output_store
        self._stores = [output_store, *input_stores]
        self._max_nodes = max_nodes
        self._executor = executor
        self._jobs = jobs
        self._num_threads = num_threads
        self._progress = progress

        # Runs that must not be made (again): those in the stores and those of this grid, since the same
        # network may be there more than once
        self._known_ids: Set[str] = set().union(*(store.completed_run_ids() for store in self._stores))
        _logger.info(f"Runs already stored: {len(self._known_ids)}")
        # Runs of this grid that have not ended
        self._pending_ids: Set[str] = set()
        self._num_stored = 0

        self._ready: Deque[Tuple[_Run, Optional[SourceRun]]] = deque()
        # By ID of the run that they need
        self._waiting: Dict[str, List[_Run]] = defaultdict(list)
        self._running: Dict[Future, Union[Path, _Run]] = {}

    def run(self, network_paths: Iterable[Path]) -> None:
        # The networks are read one at a time, only when there is nothing else to do
        networks = deque(network_paths)
        while networks or self._ready or self._running:
            while len(self._running) < self._jobs and (self._ready or networks):
                if self._ready:
                    self._start(*self._ready.popleft())
                else:
                    path = networks.popleft()
                    self._running[self._executor.submit(read_network_file, path)] = path

            finished, _ = wait(self._running, return_when=FIRST_COMPLETED)
            for future in finished:
                task = self._running.pop(future)
                if isinstance(task, _Run):
                    self._on_run_finished(task, future)
                else:
                    self._on_network_read(task, future)

    def _start(self, run: _Run, source: Optional[SourceRun]) -> None:
        _logger.info(f"{run}: started")
        future = self._executor.submit(
            dismantle, run.network, run.variant, self._threshold, source, self._num_threads, self._jobs,
        )
        self._running[future] = run

    def _on_network_read(self, path: Path, future: Future) -> None:
        """Plan the runs on a network."""
        if error := future.exception():
            _logger.error(f"{path} cannot be read", exc_info=error)
            self.failures.append(Failure(network_name(path), None, _describe(error)))
            self._progress.update(len(self._variants))
            return

        network = future.result()
        if self._max_nodes is not None and network.num_nodes > self._max_nodes:
            _logger.info(f"Skipping {network.name}: it has {network.num_nodes} nodes")
            self._progress.update(len(self._variants))
            return

        runs = []
        for variant in self._variants:
            if not accepts(variant, network):
                _logger.warning(f"Skipping {variant.short_key} on {network.name}: it has {network.num_nodes} nodes, "
                                f"and the method accepts {variant.method.max_nodes}")
                self._progress.update()
                continue
            run = _Run(network, variant, network.run_id(variant, self._threshold))
            if run.run_id in self._known_ids:
                _logger.info(f"{run} is already done. Skipping")
                self._progress.update()
                continue
            self._known_ids.add(run.run_id)
            self._pending_ids.add(run.run_id)
            runs.append(run)

        source_ids = {
            run.run_id: network.run_id(run.variant.dependency, self._threshold)
            for run in runs if run.variant.dependency is not None
        }
        # In one go, because reading is slow
        done_ids = {
            source_id for source_id in source_ids.values()
            if source_id in self._known_ids and source_id not in self._pending_ids
        }
        stored = read_source_runs(done_ids, self._stores)
        for run in runs:
            source_id = source_ids.get(run.run_id)
            if source_id is None or source_id in stored:
                self._ready.append((run, stored.get(source_id)))
            elif source_id in self._pending_ids:
                self._waiting[source_id].append(run)
            else:
                self._fail(run, f"it needs {run.variant.dependency.short_key}, which has no run on {network.name}")

    def _on_run_finished(self, run: _Run, future: Future) -> None:
        if error := future.exception():
            reason = _describe(error)
            # If the process was stopped, there is nothing useful in the traceback
            _logger.error(f"{run}: failed, {reason}", exc_info=None if _was_stopped(error) else error)
            self._fail(run, reason)
            return

        record = future.result()
        # If the results cannot be stored there is no point in going on: this error stops everything
        self._output_store.append([record])
        self._pending_ids.remove(run.run_id)
        self._num_stored += 1
        if self._num_stored % MIN_PARTS_TO_COMPACT == 0:
            _compact(self._output_store)
        self._progress.update()
        _logger.info(f"{run}: rem_num {record['rem_num']}, r_auc {record['r_auc']:.6g}")

        source = SourceRun(
            run.run_id,
            np.array([removal.node_id for removal in record["removals"]], dtype=np.int64),
            record["removals"][-1].lcc_size,
        )
        # Before the others: the network is likely to be still in memory
        self._ready.extendleft((waiting, source) for waiting in reversed(self._waiting.pop(run.run_id, [])))

    def _fail(self, run: _Run, reason: str) -> None:
        """Record a failure, that of the runs that need this one included."""
        self._pending_ids.remove(run.run_id)
        self.failures.append(Failure(run.network.name, run.variant.short_key, reason))
        self._progress.update()
        for waiting in self._waiting.pop(run.run_id, []):
            self._fail(waiting, f"it needs {run.variant.short_key}, which failed")


def _compact(store: RunStore) -> None:
    """Merge the files of a store, if they are many. It only makes reading faster, so a failure is not an error."""
    try:
        store.compact(min_parts=MIN_PARTS_TO_COMPACT)
    except (CorruptPartError, OSError) as e:
        _logger.warning(f"The files of {store.path} cannot be merged. They are all still there: {e}")


def _was_stopped(error: BaseException) -> bool:
    return isinstance(error, (TimeoutError, ProcessError))


def _describe(error: BaseException) -> str:
    if isinstance(error, TimeoutError):
        return "time limit reached"
    if isinstance(error, ProcessError):
        return "its process ended, e.g. it crashed or the memory was not enough"

    return f"{type(error).__name__}: {error}"


def run_grid(
        network_paths: Sequence[Path],
        variants: Sequence[MethodVariant],
        threshold: float,
        output_store: RunStore,
        input_stores: Sequence[RunStore] = (),
        jobs: int = 1,
        num_threads: int = 1,
        timeout: Optional[float] = None,
        max_nodes: Optional[int] = None,
        separate_processes: bool = False,
) -> List[Failure]:
    """Run every variant on every network and store each result as soon as it is available.

    Runs already stored are skipped. They are identified by the content of the network and not by its name,
    hence the networks are always loaded. The methods with a ``max_nodes`` are not run on the larger networks.

    Args:
        network_paths: Files of the networks.
        variants: Variants to run, with those on which they depend. See :func:`with_dependencies`.
        threshold: Target size of the LCC, as a fraction of the network size.
        output_store: Where the results are stored.
        input_stores: Other stores with runs that should not be repeated.
        jobs: Number of runs to make at the same time. If they are more than one, each is in a process of its own.
        num_threads: Threads that each run can use.
        timeout: Time limit for each run, in seconds. It includes the time to load the network.
        max_nodes: Skip the networks with more nodes.
        separate_processes: Use another process also with one job and no time limit.

    Returns:
        The runs that failed. The others are not affected.

    Raises:
        ValueError: If ``jobs`` or ``num_threads`` are not positive.
        OSError: If the results cannot be stored.
    """
    if min(jobs, num_threads) < 1:
        raise ValueError("At least one job and one thread are needed")

    with (
        tqdm(total=len(network_paths) * len(variants), desc="Runs", unit="run") as progress,
        _open_executor(jobs, timeout, separate_processes) as executor,
    ):
        grid = _Grid(variants, threshold, output_store, input_stores, max_nodes, executor, jobs, num_threads, progress)
        grid.run(network_paths)
        _compact(output_store)

    return grid.failures


def with_dependencies(variants: Iterable[MethodVariant]) -> List[MethodVariant]:
    """Put every variant after the one that it depends on, which is added if it is missing.

    Raises:
        KeyError: If a dependency is not registered.
        ValueError: If there is a cycle, or a dependency has more than one variant.
    """
    variants = list(variants)
    requested = {variant.key for variant in variants}

    ordered = {}
    for variant in variants:
        chain = {}
        while variant is not None and variant.key not in ordered:
            if variant.key in chain:
                raise ValueError(f"Cyclic dependency: {' -> '.join([*chain, variant.key])}")
            chain[variant.key] = variant
            variant = variant.dependency

        for variant in reversed(chain.values()):
            if variant.key not in requested:
                _logger.info(f"Added {variant.short_key}, needed by other methods")
            ordered[variant.key] = variant

    return list(ordered.values())
