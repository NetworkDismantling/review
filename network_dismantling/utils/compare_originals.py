"""Compare the methods written again for this package with the code of their authors.

Both dismantle the same networks: they must remove the same nodes, in the same order. The networks are
those in the given directories, random ones (that have many nodes with equal scores), or both.

The code of the authors is in the ``original`` sub-package of each method, whose ``ORIGINALS`` has a
function for each method. It has the same arguments, plus ``timeout``. ``APPROXIMATE``, if any, says why the
removals of some of them may be different.

There is a row for each comparison in the output file, written as soon as it is available. At the end, a table
says how many comparisons of each method had each outcome. The exit code is 1 if any comparison finds a
difference or fails. Those that reach the time limit are reported, but they say nothing about the result.
Neither do the differences from a program that only gives an approximate solution: a warning says which.
"""
import csv
import logging
from collections import Counter
from dataclasses import asdict, dataclass, fields
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from subprocess import TimeoutExpired
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from graph_tool import Graph, seed_rng
from graph_tool.generation import circular_graph, lattice, price_network

from network_dismantling import dismantling_methods
from network_dismantling.common.cli_arguments import (
    add_max_nodes_argument,
    add_network_arguments,
    add_threshold_argument,
    make_parser,
    parse_variants,
    positive_float,
    selected_networks,
    setup_logging,
)
from network_dismantling.common.dataset_providers import load_network, network_name
from network_dismantling.common.removal import removal_node_ids
from network_dismantling.common.storage.run_identity import collect_provenance, network_hash
from network_dismantling.registry import DismantlingMethod, MethodVariant

logger = logging.getLogger(__name__)

IDENTICAL, DIFFERENT, TIMEOUT, FAILED = "identical", "different", "timeout", "failed"
# Different, from a program that is declared as approximate
APPROXIMATE = "approximate"


@dataclass
class Comparison:
    """A row of the output. Times are in seconds, and include the conversion of the network."""

    network: str
    network_hash: str
    num_nodes: int
    num_edges: int
    variant: str
    stop_condition: int
    outcome: str
    num_removals: Optional[int] = None
    num_removals_original: Optional[int] = None
    first_difference: Optional[int] = None  # Position in the sequence of removals, from 0
    time: Optional[float] = None
    time_original: Optional[float] = None
    commit: Optional[str] = None


def _original_module(method: DismantlingMethod) -> Optional[ModuleType]:
    module_name = f"{method.function.__module__.rpartition('.')[0]}.original"

    return None if find_spec(module_name) is None else import_module(module_name)


def find_original(method: DismantlingMethod) -> Optional[Callable[..., Mapping[str, Any]]]:
    """Return the function that runs the code of the authors, or None if it is not available."""
    module = _original_module(method)

    return None if module is None else module.ORIGINALS.get(method.key)


def why_approximate(method: DismantlingMethod) -> Optional[str]:
    """Return why the code of the authors may remove other nodes, or None if it must remove the same ones."""
    return getattr(_original_module(method), "APPROXIMATE", {}).get(method.key)


def first_difference(first: List[int], second: List[int]) -> Optional[int]:
    """Return the first position at which two sequences differ, or None if they are equal."""
    if first == second:
        return None

    return next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))


def compare(
        network: Graph,
        variant: MethodVariant,
        original: Callable[..., Mapping[str, Any]],
        stop_condition: int,
        timeout: Optional[float] = None,
        logger: logging.Logger = logging.getLogger("dummy"),
) -> Dict[str, Any]:
    """Run a method and its original code.

    Args:
        network: The network. It is not modified.
        variant: The method and its parameters.
        original: See :func:`find_original`.
        stop_condition: Target size of the LCC.
        timeout: Time limit for the original code, in seconds.
        logger: Logger instance.

    Returns:
        The fields of :class:`Comparison` about the result.
    """
    run = variant.run(network=network.copy(), stop_condition=stop_condition, logger=logger)
    removals = removal_node_ids(run["removals"])
    result = {"num_removals": len(removals), "time": run["prediction_time"]}
    try:
        original_run = original(
            network=network.copy(),
            stop_condition=stop_condition,
            generator_args={"stop_condition": stop_condition, "timeout": timeout, **variant.parameters},
            logger=logger,
        )
    except TimeoutExpired:
        return {**result, "outcome": TIMEOUT}

    original_removals = removal_node_ids(original_run["removals"])
    position = first_difference(removals, original_removals)

    return {
        **result,
        "outcome": IDENTICAL if position is None else DIFFERENT,
        "num_removals_original": len(original_removals),
        "first_difference": position,
        "time_original": original_run["prediction_time"],
    }


def random_networks(number: int, seed: int = 0) -> Iterator[Tuple[str, Graph]]:
    """Generate small networks of different kinds. One in ten is larger, with up to 2600 nodes."""
    random = np.random.default_rng(seed)
    seed_rng(seed + 1)  # With 0, graph-tool would choose a random seed
    for i in range(number):
        num_nodes = int(random.integers(3, 2600 if i % 10 == 9 else 300))
        kind = ("sparse", "dense", "price", "lattice", "ring")[i % 5]
        if kind in ("sparse", "dense"):
            # With loops, parallel edges and isolated nodes
            num_edges = int(num_nodes * (random.uniform(0.5, 1.5) if kind == "sparse" else random.uniform(1.5, 4)))
            network = Graph(directed=False)
            network.add_vertex(num_nodes)
            network.add_edge_list(random.integers(0, num_nodes, (num_edges, 2)))
        elif kind == "price":
            network = price_network(num_nodes, m=int(random.integers(1, 4)), directed=False)
        elif kind == "lattice":
            network = lattice([int(num_nodes ** 0.5) + 1] * 2)
        else:
            network = circular_graph(num_nodes, 2)
        network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)

        yield f"random_{kind}_{seed}_{i}", network


def compare_grid(
        variants: Sequence[MethodVariant],
        networks: Iterable[Tuple[str, Graph]],
        threshold: float,
        output: Path,
        timeout: Optional[float] = None,
) -> Counter:
    """Do all the comparisons, and return how many had each outcome.

    Args:
        variants: Variants to compare, without a reinsertion.
        networks: Name and content of the networks.
        threshold: Target size of the LCC, as a fraction of the network.
        output: CSV file to create.
        timeout: Time limit for each run of the original code, in seconds.

    Raises:
        FileExistsError: If the file already exists.
        ValueError: If a method has no original code, or a variant has a reinsertion.
    """
    originals = {variant.method.key: find_original(variant.method) for variant in variants}
    missing = [key for key, original in originals.items() if original is None]
    if missing:
        raise ValueError(f"The original code of these methods is not available: {', '.join(missing)}")
    if any(variant.reinsertion is not None for variant in variants):
        raise ValueError("The reinsertion is a separate step: compare the method without it")

    approximate = {}
    for method in {variant.method.key: variant.method for variant in variants}.values():
        if reason := why_approximate(method):
            approximate[method.key] = reason
            logger.warning(f"{method.key} is not expected to remove exactly the same nodes: {reason}")

    commit = collect_provenance([])["commit"]
    outcomes = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite the results of another comparison
    with output.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(Comparison)])
        writer.writeheader()
        for name, network in networks:
            stop_condition = int(np.ceil(network.num_vertices() * threshold))
            for variant in variants:
                try:
                    result = compare(network, variant, originals[variant.method.key], stop_condition,
                                     timeout=timeout, logger=logger)
                except Exception as e:
                    logger.exception(f"{variant.key} failed on {name}: {e}")
                    result = {"outcome": FAILED}
                if result["outcome"] == DIFFERENT and variant.method.key in approximate:
                    result["outcome"] = APPROXIMATE
                comparison = Comparison(
                    network=name,
                    network_hash=network_hash(network),
                    num_nodes=network.num_vertices(),
                    num_edges=network.num_edges(),
                    variant=variant.key,
                    stop_condition=stop_condition,
                    commit=commit,
                    **result,
                )
                writer.writerow(asdict(comparison))
                file.flush()
                outcomes[comparison.outcome] += 1
                logger.info(f"{name}, {variant.key}: {comparison.outcome}")

    return outcomes


def summarize(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Return a row for each variant: how many comparisons had each outcome, and the size of the largest network.

    Only the networks where the original program ended count for the size.

    Args:
        comparisons: The output file of :func:`compare_grid`, or more of them together.
    """
    outcomes = [IDENTICAL, APPROXIMATE, DIFFERENT, TIMEOUT, FAILED]
    table = pd.crosstab(comparisons["variant"], comparisons["outcome"]).reindex(columns=outcomes, fill_value=0)
    table = table.loc[comparisons["variant"].unique(), table.any()]
    ended = comparisons[~comparisons["outcome"].isin([TIMEOUT, FAILED])]
    table["max_nodes"] = ended.groupby("variant")["num_nodes"].max().reindex(table.index, fill_value=0)

    return table.rename_axis(columns=None).reset_index()


def _all_networks(num_random: int, paths: Iterable[Path], max_nodes: Optional[int]) -> Iterator[Tuple[str, Graph]]:
    yield from random_networks(num_random)
    # From the smallest file
    for path in sorted(paths, key=lambda path: path.stat().st_size):
        network = load_network(path, logger=logger)
        if max_nodes is None or network.num_vertices() <= max_nodes:
            yield network_name(path), network


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = make_parser(__doc__, prog)
    parser.add_argument("-m", "--methods", nargs="+", metavar="METHOD",
                        default=[key for key, method in dismantling_methods.items() if find_original(method)],
                        help="Methods to compare, e.g. CollectiveInfluence:l=2. By default, all those with the "
                             "original code")
    add_network_arguments(parser, required=False)
    add_max_nodes_argument(parser)
    parser.add_argument("--random", type=int, default=0, metavar="N", help="Number of random networks")
    add_threshold_argument(parser)
    parser.add_argument("--timeout", type=positive_float, metavar="SECONDS",
                        help="Time limit for each run of the original code")
    parser.add_argument("-o", "--output", type=Path, required=True, metavar="FILE", help="CSV file to create")
    args = parser.parse_args(argv)
    setup_logging()

    paths = selected_networks(parser, args)
    if not paths and not args.random:
        parser.error("There are no networks: use --location, --random, or both")
    try:
        outcomes = compare_grid(
            parse_variants(args.methods), _all_networks(args.random, paths, args.max_nodes), args.threshold,
            args.output, args.timeout,
        )
    except (FileExistsError, ValueError) as e:
        parser.error(str(e))

    if outcomes:
        print(summarize(pd.read_csv(args.output)).to_string(index=False))
    logger.info(f"Comparisons: {', '.join(f'{number} {outcome}' for outcome, number in outcomes.items())}")
    if outcomes[DIFFERENT] or outcomes[FAILED]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
