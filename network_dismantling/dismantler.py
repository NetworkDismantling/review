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

# TODO move the todos to the GitHub discussion and issues

# TODO: Parameters:
#       - allow to pass parameters to the heuristics
#       - define a way to configure the parameters of the heuristics, and show information / errors
#           if the parameters are not correct
#       - allow heuristics to re-run the same network with different parameters
#           and/or to complete some missing runs
#       - when providing dependencies, check if the dependency was already run with the requested parameters!
# TODO allow parallel execution of the heuristics
# TODO improve pool performance by using a single pool for all the heuristics.
#       Can we spawn a worker for each network and heuristic?
#       A worker for each heuristic is not a good idea, if they have multiple parameters.
#       Moreover, the network processing should be done only once anyway to avoid overhead...
#       Plus, I really don't like the idea of having a ton of tasks submitted to the pool at the same time.
#       I would like to submit them in batches.
# TODO (big todo actually): it would be nice to use boost data structures and pass the data to the heuristics
#       without using text edge lists.

import argparse
import logging
from datetime import timedelta
from logging.handlers import QueueHandler
from pathlib import Path
from time import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from graph_tool import Graph
from tqdm.auto import tqdm

from network_dismantling.common.logging import LogQueueManager, TqdmLoggingHandler
from network_dismantling.common.removal import normalize_removals
from network_dismantling.common.storage.run_identity import (
    DEFAULT_PROVENANCE_PACKAGES,
    collect_provenance,
    make_run_id,
    network_hash,
)
from network_dismantling.common.storage.run_store import RunStore

try:
    from torch import multiprocessing, cuda
except ImportError:
    import multiprocessing

    # TODO maybe improve this cuda mock?
    from types import SimpleNamespace

    cuda = SimpleNamespace(is_available=lambda: False)

from network_dismantling.common.dataset_providers import (
    list_files,
    load_single_network,
)

# # Remove the OpenMP threads. Use data parallelism instead
# from graph_tool.all import openmp_set_num_threads
# from os import environ
# environ["OMP_NUM_THREADS"] = "1"
# openmp_set_num_threads(1)

logger = None

DEFAULT_OUTPUT = Path("results/runs")

# Every run is stored in a file of its own. Merge them only when they are enough to slow down reading.
MIN_PARTS_TO_COMPACT = 100


def pool_initializer(log_queue,
                     log_level=logging.INFO,
                     lock: Union[multiprocessing.Lock, None] = None,
                     ):
    global logger

    logging.basicConfig(
        format="%(message)s",
        # stream=sys.stdout,
        level=log_level,
        handlers=[QueueHandler(log_queue)],
        # datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(__name__)
    # queue_logger.setLevel(logging.DEBUG)

    if lock is not None:
        tqdm.set_lock(lock)


def get_predictions(
        network: Graph,
        sorting_function: Callable,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs,
) -> tuple[np.ndarray, float]:
    logger.debug(f"Calling the sorting function...")
    start_time = time()

    values = sorting_function(network, **kwargs)

    time_spent = time() - start_time
    logger.debug(f"Heuristics returned. Took {timedelta(seconds=(time_spent))}")

    return values, time_spent


def validate_heuristic_imports(heuristics: List[str],
                               logger: logging.Logger = logging.getLogger("dummy"),
                               ) -> List[str]:
    """Test if imports needed by heuristics are available."""
    from network_dismantling import dismantling_methods, DismantlingMethod

    valid_heuristics = []

    for heuristic in heuristics:
        # Check if heuristic exists
        if heuristic not in dismantling_methods:
            logger.error(f"Heuristic '{heuristic}' not found in available methods")
            continue

        dismantling_method: DismantlingMethod = dismantling_methods[heuristic]

        # Check if the heuristic has required imports
        if hasattr(dismantling_method, 'required_imports') and dismantling_method.required_imports:
            missing_imports = []
            for module_name in dismantling_method.required_imports:
                try:
                    __import__(module_name)
                except ImportError:
                    missing_imports.append(module_name)

            if missing_imports:
                logger.warning(
                    f"Heuristic {dismantling_method.short_name} requires missing imports: {', '.join(missing_imports)}. "
                    f"This heuristic will be skipped."
                )
                continue

        valid_heuristics.append(heuristic)

    return valid_heuristics


def check_dependencies(heuristics: List[str],
                       logger: logging.Logger = logging.getLogger("dummy"),
                       ):
    """Check and resolve dependencies between heuristics, including cyclic dependency detection."""
    from network_dismantling import dismantling_methods, DismantlingMethod

    def check_cyclic_dependency(heuristic_key: str, chain: set) -> bool:
        """Recursively check for cyclic dependencies."""
        if heuristic_key in chain:
            return True

        method = dismantling_methods.get(heuristic_key)
        if method is None or method.depends_on is None:
            return False

        dependency_key = method.depends_on.key if hasattr(method.depends_on, 'key') else method.depends_on
        return check_cyclic_dependency(dependency_key, chain | {heuristic_key})

    # Check for cyclic dependencies before processing
    for heuristic in heuristics:
        # Check if heuristic exists
        if heuristic not in dismantling_methods:
            logger.error(f"Heuristic '{heuristic}' not found in available methods")
            raise KeyError(f"Heuristic '{heuristic}' not found in available methods")

        if check_cyclic_dependency(heuristic, set()):
            logger.error(f"Cyclic dependency detected for heuristic {heuristic}")
            raise ValueError(f"Cyclic dependency detected in heuristics chain starting from {heuristic}")

    # Reverse the list to check the dependencies in the correct order
    heuristics = heuristics[::-1]
    for i, heuristic in enumerate(heuristics):
        dismantling_method: DismantlingMethod = dismantling_methods[heuristic]
        display_name: str = dismantling_method.short_name

        depends_on: DismantlingMethod | str | None = dismantling_method.depends_on
        logger.debug(f"Checking dependencies for heuristic {display_name}")
        logger.debug(f"Depends on: {depends_on} type {type(depends_on)}")

        if depends_on is not None:
            logger.debug(f"Dismantling method {display_name} depends on {depends_on}")
            if isinstance(depends_on, str):
                depends_on = dismantling_methods.get(depends_on, None)

                if depends_on is None:
                    logger.error(f"Dependency {dismantling_method.depends_on} not found for heuristic {display_name}")
                    continue

            if depends_on.key not in heuristics:
                heuristics.insert(i + 1, depends_on.key)
                logger.info(f"Added dependency {depends_on.short_name} for heuristic {display_name}")

            elif heuristics.index(depends_on.key) < i:
                heuristics.remove(depends_on.key)
                heuristics.insert(i, depends_on.key)
                logger.debug(f"Moved dependency {depends_on.short_name} for heuristic {display_name}")
        else:
            logger.debug(f"Heuristic {display_name} does not depend on any other heuristic")

    # Reverse the list to run the heuristics in the correct order
    heuristics = heuristics[::-1]

    logger.debug(f"Final heuristics list: {heuristics}")

    return heuristics


def _optional(value, cast: Callable):
    """Convert a value that may be missing, e.g. a time that a method does not measure."""
    return None if value is None or pd.isna(value) else cast(value)


def make_run_record(run: Union[Mapping, pd.DataFrame],
                    logger: logging.Logger = logging.getLogger("dummy"),
                    **identity,
                    ) -> dict[str, Any]:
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


def read_removed_nodes(run_id: str, stores: Sequence[RunStore]) -> List[int]:
    """Return the nodes removed by a stored run, in order.

    Raises:
        KeyError: If no store has the run.
    """
    for store in stores:
        rows = store.read(columns=["removal_ids"], filter=pc.field("run_id") == run_id, skip_corrupt=True)
        if len(rows) > 0:
            return rows["removal_ids"].iloc[0].tolist()

    raise KeyError(run_id)


def dismantle_network(network_path: Path,
                      methods: Iterable["DismantlingMethod"],
                      threshold: float,
                      output_store: RunStore,
                      input_stores: Sequence[RunStore] = (),
                      completed_run_ids: Optional[Set[str]] = None,
                      logger: logging.Logger = logging.getLogger("dummy"),
                      **execution_kwargs,
                      ) -> List[str]:
    """Run the methods on a network and store every result as soon as it is available.

    Runs already stored are skipped. They are identified by the content of the network and not by
    its name, hence the network is always loaded.

    Args:
        network_path: File of the network.
        methods: Methods to run. The dependencies must come before the methods that need them.
        threshold: Target LCC size, as a fraction of the network size.
        output_store: Where the results are stored.
        input_stores: Other stores with runs that should not be repeated.
        completed_run_ids: Runs already in the stores. The new ones are added to it.
        logger: Logger.
        **execution_kwargs: Arguments for the methods about parallelism (executor, pool size, ...).

    Returns:
        The keys of the methods that failed.
    """
    stores = [output_store, *input_stores]
    if completed_run_ids is None:
        completed_run_ids = set().union(*(store.completed_run_ids() for store in stores))

    network_name = network_path.stem
    network = load_single_network(network_name, network_path, logger=logger)
    if network is None:
        raise RuntimeError(f"Failed to load network {network_name} from {network_path}")

    network_id = network_hash(network)
    network.graph_properties["network_hash"] = network.new_graph_property("string", network_id)
    network_size = network.num_vertices()
    stop_condition = int(np.ceil(network_size * threshold))

    failed = []
    for method in methods:
        run_id = make_run_id(network_hash=network_id, method=method.key, threshold=threshold)
        if run_id in completed_run_ids:
            logger.info(f"{method.short_name} was already run on {network_name}. Skipping.")
            continue

        dependency_id = None
        dependency_kwargs = {}
        if method.depends_on is not None:
            dependency = method.depends_on
            dependency_id = make_run_id(network_hash=network_id, method=dependency.key, threshold=threshold)
            try:
                dependency_kwargs[dependency.key] = read_removed_nodes(dependency_id, stores)
            except KeyError:
                logger.error(f"{method.short_name} needs {dependency.short_name}, which has no run on {network_name}")
                failed.append(method.key)
                continue

        logger.info(f"Dismantling {network_name} with {method.short_name}. "
                    f"Target LCC size: {stop_condition} ({stop_condition / network_size:.3f})")
        try:
            run = method(
                # The methods may modify the network
                network=network.copy(),
                threshold=threshold,
                stop_condition=stop_condition,
                generator_args={
                    "network_name": network_name,
                    "stop_condition": stop_condition,
                    "threshold": threshold,
                    **dependency_kwargs,
                    **execution_kwargs,
                },
                logger=logger,
                **dependency_kwargs,
                **execution_kwargs,
            )
            record = make_run_record(
                run,
                logger=logger,
                network=network_name,
                network_hash=network_id,
                network_size=network_size,
                method=method.key,
                threshold=threshold,
                source_run_id=dependency_id,
                provenance=collect_provenance(
                    sorted({*DEFAULT_PROVENANCE_PACKAGES, *(method.required_imports or [])})
                ),
            )
        except Exception as e:
            logger.exception(f"Error while dismantling {network_name} with {method.short_name}: {e}")
            failed.append(method.key)
            continue

        # Outside of the block above: if the results cannot be stored, there is no point in going on
        completed_run_ids.update(output_store.append([record]))

        logger.info(f"{method.short_name} on {network_name}: "
                    f"{record['rem_num']} removals, "
                    f"AUC {record['r_auc']:.3f}, "
                    f"normalized AUC {record['r_auc'] / network_size:.3f}")

    return failed


def main(args: argparse.Namespace,
         logger: logging.Logger = logging.getLogger("dummy")
         ) -> Dict[str, List[str]]:
    """Run the requested methods on the requested networks.

    Returns:
        The keys of the methods that failed, for each network with failures.
    """
    from multiprocessing.managers import SyncManager

    from network_dismantling import dismantling_methods

    pool_kwargs = {}

    try:
        from deadpool import Deadpool as ProcessPoolExecutor

        pool_kwargs.update({
            # "max_tasks_per_child": 25,
        })

    except ImportError:
        logger.warning("Deadpool not found. Using ProcessPoolExecutor instead.")

        from concurrent.futures import ProcessPoolExecutor

    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    # List the networks. Do not load them yet to save memory and CPU time.
    test_networks_list = list_files(
        args.location,
        max_num_vertices=args.max_num_vertices,
        filter=args.filter,
        targets=None,
    )

    if len(test_networks_list) == 0:
        logger.info(
            f"No networks found in {[str(loc) for loc in args.location]} with filters {args.filter} ."
        )
        return {}

    output_store = RunStore(args.output)
    input_stores = [RunStore(path) for path in args.input if path != args.output]
    completed_run_ids = set().union(*(store.completed_run_ids() for store in [output_store, *input_stores]))
    logger.info(f"Runs already stored: {len(completed_run_ids)}")

    # Create the Multiprocessing Manager
    mp_context: multiprocessing.context = multiprocessing.get_context("spawn")

    mp_manager: multiprocessing.Manager = SyncManager(ctx=mp_context)
    mp_manager.start()

    failures = {}

    # Create the pool
    with (
        # Create the Log Queue Manager to handle logging from multiple processes
        LogQueueManager(
            logger=logger,
            mp_manager=mp_manager,
        ) as log_mgr,

        # Create the Process Pool Executor to run heuristics in parallel
        ProcessPoolExecutor(
            max_workers=args.jobs,
            mp_context=mp_context,
            initializer=pool_initializer,
            initargs=(log_mgr.queue,
                      logger.level,
                      multiprocessing.Lock(),
                      ),
            **pool_kwargs,
        ) as executor,

        tqdm(
            test_networks_list,
            desc="Networks",
            position=0,
        ) as tqdm_test_network_list
    ):
        for network_path in tqdm_test_network_list:
            tqdm_test_network_list.set_description(f"Networks ({network_path.stem})")

            with tqdm([dismantling_methods[key] for key in args.heuristics],
                      desc="Heuristics",
                      position=1,
                      leave=False,
                      ) as tqdm_methods:
                failed = dismantle_network(
                    network_path=network_path,
                    methods=tqdm_methods,
                    threshold=args.threshold,
                    output_store=output_store,
                    input_stores=input_stores,
                    completed_run_ids=completed_run_ids,
                    logger=logger,
                    executor=executor,
                    pool_size=args.jobs,
                    mp_manager=mp_manager,
                )
            if failed:
                failures[network_path.stem] = failed

        # Close the pool
        executor.shutdown(
            wait=True,
            cancel_futures=False,
        )

    output_store.compact(min_parts=MIN_PARTS_TO_COMPACT)

    return failures


if __name__ == "__main__":
    from network_dismantling import dismantling_methods, DismantlingMethod

    # Create the logger
    logging.basicConfig(
        format="%(asctime)s :: %(levelname)-8s :: %(processName)s :: %(message)s",
        # stream=sys.stdout,
        level=logging.DEBUG,
        handlers=[TqdmLoggingHandler()],
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=[],
        nargs="*",
        required=False,
        help="Other result directories. The runs that they contain are not repeated.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        required=False,
        help="Directory where the results are stored. The runs that it already contains are not repeated. "
             "(default: %(default)s)",
    )

    parser.add_argument(
        "-l",
        "--location",
        type=Path,
        default=None,
        required=True,
        nargs="+",
        help="Location of the dataset (directory)",
    )

    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.1,
        help="Dismantling target Largest Connected Component threshold [0,1]",
    )

    parser.add_argument(
        "-H",
        "--heuristics",
        type=str,
        choices=sorted(dismantling_methods.keys()) + ["all"],
        # default="all",
        required=True,
        nargs="+",
        help="Dismantling heuristics to run. "
             "See the repository README for more information.",
    )

    parser.add_argument(
        "-F",
        "--filter",
        type=str,
        default="*",
        nargs="*",
        required=False,
        help="Test folder filter",
    )

    parser.add_argument(
        "-mnv",
        "--max_num_vertices",
        type=int,
        default=None,
        help="Filter the networks given the maximum number of vertices.",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        type=str.upper,
        choices=["INFO", "DEBUG", "WARNING", "ERROR"],
        default="INFO",
        help="Verbosity level (case insensitive)",
    )

    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Number of jobs.",
    )

    # parser.add_argument(
    #     "-sa",
    #     "--simultaneous_access",
    #     type=int,
    #     default=float('inf'),
    #     help="Maximum number of simultaneous predictions on torch CUDA device.",
    # )

    args, cmdline_args = parser.parse_known_args()
    if cmdline_args:
        logger.warning(f"Unused arguments: {cmdline_args}")

    logger.setLevel(logging.getLevelName(args.verbose))

    args.output = args.output.resolve()
    args.input = [path.resolve() for path in args.input]

    for path in [args.output, *args.input]:
        if path.is_file() or path.suffix in {".csv", ".parquet"}:
            parser.error(f"{path} is not a directory. Results are no longer stored in a single file.")
    for path in args.input:
        if not path.is_dir():
            parser.error(f"{path} does not exist.")

    logger.info(f"Results directory: {args.output}")

    if "all" in args.heuristics:
        args.heuristics = list(dismantling_methods.keys())

    logger.info(f"Running the following heuristics: {', '.join(args.heuristics)}")

    # Validate that required imports are available
    args.heuristics = validate_heuristic_imports(args.heuristics, logger=logger)

    if not args.heuristics:
        logger.error("No valid heuristics to run after import validation.")
        import sys

        sys.exit(1)

    # Check the dependencies of the heuristics
    args.heuristics = check_dependencies(args.heuristics, logger=logger)

    # Show the citation for the heuristics
    for heuristic in args.heuristics:
        dismantling_method: DismantlingMethod = dismantling_methods[heuristic]
        display_name: str = dismantling_method.name
        display_name_short: str = dismantling_method.short_name
        logger.info(
            f"\n"
            f"==================================\n"
            f"Cite {display_name} ({display_name_short}) as:\n"
            f"{dismantling_method.citation.strip()}\n"
            f"==================================\n"
        )

    failures = main(args=args,
                    logger=logger,
                    )
    if failures:
        for network_name, failed_methods in failures.items():
            logger.error(f"Failed on {network_name}: {', '.join(failed_methods)}")

        raise SystemExit(1)
