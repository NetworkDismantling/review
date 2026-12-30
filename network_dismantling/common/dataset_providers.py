"""Find and load the files of the networks."""
import logging
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from graph_tool import Graph, GraphView
from graph_tool.generation import label_parallel_edges, label_self_loops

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


def simplify_network(network: Graph) -> Graph:
    """Return the network without self-loops and parallel edges, or the network itself if there are none.

    They do not change its components, but the methods would count them, e.g. in the degree.
    """
    is_extra = label_self_loops(network, mark_only=True).a.astype(bool) | label_parallel_edges(network).a.astype(bool)
    if not is_extra.any():
        return network

    # A copy, so that the indices of the edges have no holes
    return Graph(GraphView(network, efilt=network.new_edge_property("bool", vals=~is_extra)), prune=True)


def load_network(path: Path, logger: logging.Logger = logging.getLogger("dummy"), simplify: bool = True) -> Graph:
    """Load a network, as the dismantling methods need it.

    The vertex property ``static_id``, that identifies the nodes in the results, is added if it is missing.
    The directions of the edges are ignored.

    Args:
        path: File of the network.
        logger: Logger.
        simplify: Drop the self-loops and the parallel edges. If the network was directed, two edges in opposite
            directions are parallel.

    Raises:
        OSError: If the file cannot be read.
    """
    name = network_name(path)
    network = load_graph(str(path))

    if network.is_directed():
        logger.warning(f"Network {name} is directed. Converting to undirected by ignoring edge directions.")
        network.set_directed(False)
    if simplify:
        num_edges = network.num_edges()
        network = simplify_network(network)
        if network.num_edges() < num_edges:
            logger.info(f"Network {name}: {num_edges - network.num_edges()} self-loops and parallel edges are ignored")
    if "static_id" not in network.vertex_properties:
        network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=network.vertex_index)
    network.graph_properties["filename"] = network.new_graph_property("string", name)

    return network
