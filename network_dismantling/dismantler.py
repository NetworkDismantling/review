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
"""Dismantle networks and store the results. Runs that are already stored are not repeated.

Methods are written as in these examples:

    GDM                                    as published, with its own reinsertion if it has one
    all                                    all the methods, with all their default values
    CollectiveInfluence:l=1,2              some values of a parameter
    GND+smallest_component:order=degree    followed by a reinsertion
    CoreGDM+none                           without its own reinsertion

'ndbench methods' lists the methods, their parameters and the accepted values.
"""
import argparse
import logging
import signal
from pathlib import Path
from tempfile import TemporaryFile
from typing import Iterable, List, Optional, Sequence

from network_dismantling.common.cli_arguments import (
    DEFAULT_RESULTS,
    add_max_nodes_argument,
    add_network_arguments,
    add_threshold_argument,
    add_verbosity_argument,
    make_parser,
    parse_variants,
    positive_float,
    positive_int,
    results_directory,
    selected_networks,
    setup_logging,
    with_available_packages,
)
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.registry import MethodVariant
from network_dismantling.runner import accepts, read_network_file, run_grid, with_dependencies

logger = logging.getLogger(__name__)


def log_citations(variants: Iterable[MethodVariant]) -> None:
    """Show the papers to cite, each with the dismantling and reinsertion methods that it proposes."""
    names = {}
    for variant in variants:
        for method in (variant.method, variant.reinsertion and variant.reinsertion.method):
            if method is not None and method.citation.strip():
                names.setdefault(method.citation.strip(), {})[method.name] = None
    for citation, methods in names.items():
        logger.info(f"Cite {', '.join(methods)} as:\n{citation}\n")


def print_runs(
        network_paths: Iterable[Path],
        variants: Sequence[MethodVariant],
        threshold: float,
        stores: Iterable[RunStore],
        max_nodes: Optional[int] = None,
) -> List[Path]:
    """Print a line for each run of a grid, that says if it is already stored.

    Returns:
        The networks that cannot be read.
    """
    unreadable = []
    stored_ids = set().union(*(store.completed_run_ids() for store in stores))
    for path in network_paths:
        try:
            network = read_network_file(path)
        except Exception as e:  # As when they are run: the other networks are not affected
            logger.error(f"{path} cannot be read: {e}")
            unreadable.append(path)
            continue
        if max_nodes is not None and network.num_nodes > max_nodes:
            continue
        for variant in variants:
            if not accepts(variant, network):
                continue
            state = "stored" if network.run_id(variant, threshold) in stored_ids else "to run"
            print(f"{state}\t{network.name}\t{variant.short_key}")

    return unreadable


def _check_output(store: RunStore) -> None:
    """Exit if the results cannot be written: otherwise it would be found out at the end of the first run."""
    try:
        store.path.mkdir(parents=True, exist_ok=True)
        with TemporaryFile(dir=store.path):
            pass
    except OSError as e:
        logger.error(f"The results cannot be written in {store.path}: {e}")
        raise SystemExit(1) from None


def _stop_on_signals() -> None:
    """Handle the other requests to stop as Ctrl-C. By default, the other processes would be left behind."""
    # From a cluster that stops the job
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    # From a terminal that is closed, unless the command was started with nohup
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, signal.default_int_handler)


def _parse_arguments(argv: Optional[Sequence[str]], prog: Optional[str]) -> argparse.Namespace:
    parser = make_parser(__doc__, prog)
    parser.add_argument("-m", "--methods", nargs="+", required=True, metavar="METHOD", help="Methods to run, or 'all'")
    add_network_arguments(parser)
    add_max_nodes_argument(parser)
    add_threshold_argument(parser)
    parser.add_argument("-o", "--output", type=results_directory, default=str(DEFAULT_RESULTS), metavar="DIR",
                        help="Where the results are stored (default: %(default)s)")
    parser.add_argument("-i", "--input", type=results_directory, nargs="+", default=[], metavar="DIR",
                        help="Other directories of results, whose runs are not repeated")
    parser.add_argument("-j", "--jobs", type=positive_int, default=1,
                        help="Runs to make at the same time, each in a process of its own (default: %(default)s)")
    parser.add_argument("--threads", type=positive_int, default=1,
                        help="Threads for each run (default: %(default)s). With more than one, some methods may swap "
                             "nodes with nearly the same score")
    parser.add_argument("--timeout", type=positive_float, metavar="SECONDS", help="Time limit for each run")
    parser.add_argument("--dry-run", action="store_true", help="Only list the runs, and whether they are stored")
    add_verbosity_argument(parser)

    args = parser.parse_args(argv)
    for path in args.input:
        if not path.is_dir():
            parser.error(f"{path} does not exist")
    args.input = [path for path in args.input if path != args.output]

    # Everything is checked before starting
    args.networks = selected_networks(parser, args)
    try:
        args.variants = parse_variants(args.methods)
    except ValueError as e:
        parser.error(str(e))

    return args


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    args = _parse_arguments(argv, prog)
    setup_logging(args.verbosity)

    variants: List[MethodVariant] = with_dependencies(with_available_packages(args.variants))
    if not variants:
        logger.error("None of the methods can be run")
        raise SystemExit(1)

    output_store = RunStore(args.output)
    input_stores = [RunStore(path) for path in args.input]
    if args.dry_run:
        if print_runs(args.networks, variants, args.threshold, [output_store, *input_stores], args.max_nodes):
            raise SystemExit(1)
        return

    _check_output(output_store)
    log_citations(variants)
    logger.info(f"Running {len(variants)} variants on {len(args.networks)} networks. Results in {output_store.path}")
    _stop_on_signals()
    try:
        failures = run_grid(
            args.networks,
            variants,
            args.threshold,
            output_store,
            input_stores,
            jobs=args.jobs,
            num_threads=args.threads,
            timeout=args.timeout,
            max_nodes=args.max_nodes,
            separate_processes=True,
        )
    except KeyboardInterrupt:
        logger.error("Interrupted. The runs that ended are stored: use the same command to make the others")
        raise SystemExit(130) from None
    if failures:
        logger.error("These runs failed:\n" + "\n".join(map(str, failures)))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
