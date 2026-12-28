"""Find and load the files of the networks."""
import logging
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from graph_tool import Graph

from network_dismantling.common.loaders import load_graph

NETWORK_EXTENSIONS = (".gt", ".graphml")
# graph-tool can read them
COMPRESSION_EXTENSIONS = ("", ".xz", ".gz", ".bz2", ".zst")


def network_name(path: Path) -> Optional[str]:
    """Return the name of a file without its extension, or None if it is not a network.

    Dots are not a problem: ``LFR_mu0.1.gt.xz`` is ``LFR_mu0.1``.
    """
    for compression in COMPRESSION_EXTENSIONS:
        for extension in NETWORK_EXTENSIONS:
            name = path.name.removesuffix(extension + compression)
            if name and name != path.name:
                return name

    return None


def find_networks(locations: Iterable[Path], filters: Sequence[str] = ("*",)) -> List[Path]:
    """Return the files of the networks, sorted.

    Args:
        locations: Files, or directories. The sub-directories are not searched.
        filters: Patterns for the names of the networks in the directories, e.g. ``moreno_*``. One must match.

    Raises:
        FileNotFoundError: If a location does not exist.
        ValueError: If a file is not a network.
    """
    networks = set()
    for location in locations:
        location = Path(location).resolve()
        if not location.exists():
            raise FileNotFoundError(f"{location} does not exist")
        if location.is_file():
            if network_name(location) is None:
                raise ValueError(f"{location} is not one of the supported formats: {', '.join(NETWORK_EXTENSIONS)}. "
                                 f"Convert it first")
            networks.add(location)
            continue

        for path in location.iterdir():
            name = network_name(path)
            # The names may contain the special characters of the patterns
            if name is not None and any(name == pattern or fnmatchcase(name, pattern) for pattern in filters):
                networks.add(path)

    return sorted(networks)


def load_network(path: Path, logger: logging.Logger = logging.getLogger("dummy")) -> Graph:
    """Load a network, as the dismantling methods need it.

    The vertex property ``static_id``, that identifies the nodes in the results, is added if it is missing.
    The directions of the edges are ignored.

    Raises:
        OSError: If the file cannot be read.
    """
    name = network_name(path)
    network = load_graph(str(path))

    if network.is_directed():
        logger.warning(f"Network {name} is directed. Converting to undirected by ignoring edge directions.")
        network.set_directed(False)
    if "static_id" not in network.vertex_properties:
        network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)
    network.graph_properties["filename"] = network.new_graph_property("string", name)

    return network
