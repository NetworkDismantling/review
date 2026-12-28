"""What the commands have in common: arguments, selection of the methods and logging."""
import argparse
import logging
from importlib.util import find_spec
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from network_dismantling import dismantling_methods, named_variants, reinsertion_methods, unavailable_modules
from network_dismantling.common.dataset_providers import find_networks
from network_dismantling.common.logging import TqdmLoggingHandler
from network_dismantling.registry import MethodVariant, all_variants, select_variants

DEFAULT_RESULTS = Path("results/runs")

_logger = logging.getLogger(__name__)


def make_parser(documentation: str, prog: Optional[str]) -> argparse.ArgumentParser:
    """Return a parser that shows the documentation of the command as it is written.

    Args:
        documentation: The docstring of the module.
        prog: How the command was called, if not by the name of its module.
    """
    return argparse.ArgumentParser(
        prog=prog, description=documentation, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False,
    )


def fraction(text: str) -> float:
    """Convert the text of an argument to a number between 0 and 1, not included."""
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")

    return value


def positive_int(text: str) -> int:
    """Convert the text of an argument to a positive integer."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not positive")

    return value


def positive_float(text: str) -> float:
    """Convert the text of an argument to a positive number."""
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text} is not positive")

    return value


def add_network_arguments(parser: argparse.ArgumentParser, required: bool = True) -> None:
    """Add the arguments that choose the networks. See :func:`selected_networks`."""
    parser.add_argument("-l", "--location", type=Path, nargs="+", required=required, default=[],
                        help="Files of the networks, or directories that contain them")
    parser.add_argument("-F", "--filter", nargs="+", default=["*"], metavar="PATTERN",
                        help="Only the networks of the directories whose name matches, e.g. 'moreno_*'")


def add_max_nodes_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-nodes", type=positive_int, metavar="N", help="Skip the networks with more nodes")


def selected_networks(parser: argparse.ArgumentParser, args: argparse.Namespace) -> List[Path]:
    """Return the files chosen with the arguments. If there are none, exit with an error."""
    try:
        paths = find_networks(args.location, args.filter)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    if args.location and not paths:
        parser.error(f"No networks in {', '.join(map(str, args.location))} with a name like {' or '.join(args.filter)}")

    return paths


def add_threshold_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-t", "--threshold", type=fraction, default=0.1,
                        help="Target size of the largest connected component (LCC), as a fraction of the network "
                             "(default: %(default)s)")


def add_results_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments that choose which results to read, and how to sort them."""
    parser.add_argument("-r", "--results", type=results_directory, nargs="+", default=[DEFAULT_RESULTS], metavar="DIR",
                        help=f"Directories of the results (default: {DEFAULT_RESULTS})")
    parser.add_argument("-q", "--query", help="Which results, e.g. 'threshold == 0.1 and network_size < 1000', or "
                                              "'network in @review_networks'. See pandas.DataFrame.query")
    parser.add_argument("--metric", default="r_auc",
                        choices=["r_auc", "rem_num", "average_dmg", "slcc_peak_at", "lcc_size_at_peak",
                                 "slcc_size_at_peak", "prediction_time", "dismantle_time"],
                        help="What the methods are compared on (default: %(default)s)")
    parser.add_argument("--descending", action="store_true", help="The highest value is the best")


def results_directory(text: str) -> Path:
    """Convert the text of an argument to the directory of a :class:`RunStore`, that may not exist yet."""
    path = Path(text).resolve()
    if path.is_file() or path.suffix in {".csv", ".parquet"}:
        raise argparse.ArgumentTypeError(f"{text} is not a directory. Results are no longer in a single file: "
                                         f"import those of the previous versions with 'ndbench import'")

    return path


def parse_variants(texts: Iterable[str]) -> List[MethodVariant]:
    """Return the variants to run, without repetitions. See :mod:`network_dismantling.registry`.

    Methods that are the best of a grid are replaced by all their candidates.

    Raises:
        ValueError: If a method does not exist or is not available, or the text is not valid.
    """
    variants = {}
    for text in texts:
        try:
            selected = all_variants() if text == "all" else select_variants(text)
        except KeyError as e:
            message = f"{e} is not one of the available methods: " \
                      f"{', '.join(sorted({*dismantling_methods, *named_variants}, key=str.lower))}. " \
                      f"Reinsertion methods: {', '.join(reinsertion_methods)}."
            if unavailable_modules:
                message += f" These modules could not be imported: " \
                           f"{'; '.join(f'{name} ({reason})' for name, reason in unavailable_modules.items())}."
            raise ValueError(message) from None
        variants.update((candidate.key, candidate) for variant in selected for candidate in variant.candidates)

    return list(variants.values())


def missing_packages(method) -> List[str]:
    """Return the packages that a method needs and are not installed."""
    return [name for name in method.required_imports if find_spec(name) is None]


def with_available_packages(variants: Sequence[MethodVariant]) -> List[MethodVariant]:
    """Discard, with a warning, the variants whose method needs a package that is not installed."""
    can_run = {}
    # Every method once: it may have hundreds of variants
    for method in dict.fromkeys(variant.method for variant in variants):
        missing = missing_packages(method)
        can_run[method] = not missing
        if missing:
            _logger.warning(f"{method.key} needs packages that are not installed: {', '.join(missing)}. "
                            f"It will be skipped")

    return [variant for variant in variants if can_run[variant.method]]


def add_verbosity_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-v", "--verbosity", type=str.upper, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Level of the messages")


def setup_logging(level: str = "INFO") -> None:
    """Show the messages of this package, without breaking the progress bars."""
    logging.basicConfig(
        format="%(asctime)s :: %(levelname)-8s :: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[TqdmLoggingHandler()],
    )
    logging.getLogger("network_dismantling").setLevel(level)
