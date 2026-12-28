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

"""Convert undirected and unweighted networks to another format.

The converted files have the name of the original ones, with another extension. Files that already exist are
not replaced.
"""
import logging
from pathlib import Path
from typing import Optional, Sequence

import networkx as nx

from network_dismantling.common.cli_arguments import make_parser, setup_logging

logger = logging.getLogger(__name__)

# Names of the functions of NetworkX that read and write each format
_format_mapping = {
    "graphml": ("read_graphml", "write_graphml"),
    "net": ("read_pajek", "write_pajek"),
    "pajek": ("read_pajek", "write_pajek"),
    "adjacency": ("read_adjlist", "write_adjlist"),
    "adj": ("read_adjlist", "write_adjlist"),
    "edgelist": ("read_edgelist", "write_edgelist"),
    "edge": ("read_edgelist", "write_edgelist"),
    "edges": ("read_edgelist", "write_edgelist"),
    "el": ("read_edgelist", "write_edgelist"),
}


def get_supported_exts():
    return _format_mapping.keys()


def get_io_helpers(file=None, ext=None):
    from pathlib import Path

    if file is not None:
        ext = Path(file).suffix[1:]
    elif ext is None:
        raise ValueError("No parameter is provided")

    try:
        methods = _format_mapping[ext]
    except KeyError as e:
        raise ValueError("Format not supported {}".format(e))

    return getattr(nx.readwrite, methods[0]), getattr(nx.readwrite, methods[1])


def to_graphtool(g):
    from io import BytesIO

    from networkx import write_graphml

    from network_dismantling.common.loaders import load_graph

    with BytesIO() as io_buffer:
        write_graphml(g, io_buffer)
        io_buffer.seek(0)

        try:
            gt = load_graph(io_buffer, fmt="graphml")
        except Exception as e:
            raise e
    return gt


def _read(path: Path) -> nx.Graph:
    reader, _ = get_io_helpers(ext=path.suffix[1:])
    # Not all the readers have the same arguments
    for arguments in ({"create_using": nx.Graph, "data": (("weight", float),)}, {"create_using": nx.Graph}, {}):
        try:
            return reader(str(path), **arguments)
        except TypeError:
            continue

    raise ValueError(f"{path} cannot be read")


def convert(path: Path, output: Path, extension: str) -> Path:
    """Convert a network.

    Args:
        path: File to convert.
        output: Directory of the new file.
        extension: Extension of the new format, without the dot.

    Returns:
        The new file.

    Raises:
        FileExistsError: If the file is already there.
        ValueError: If the content is not valid.
    """
    output_path = output / path.with_suffix(f".{extension}").name
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists")

    network = _read(path)
    if extension == "gt":
        converted = to_graphtool(network)
        if (converted.num_vertices(), converted.num_edges()) != (len(network), network.number_of_edges()):
            raise ValueError(f"The number of nodes or edges of {path} changed after the conversion")
        converted.save(str(output_path))
    else:
        _, writer = get_io_helpers(ext=extension)
        writer(network, str(output_path))

    return output_path


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    formats = sorted(get_supported_exts())
    parser = make_parser(__doc__, prog)
    parser.add_argument("input", type=Path, nargs="+", help="Files to convert, or directories that contain them")
    parser.add_argument("--from", dest="input_formats", nargs="+", default=formats, choices=formats, metavar="FORMAT",
                        help=f"Extensions of the files to convert in the directories: {', '.join(formats)} "
                             f"(default: all)")
    parser.add_argument("--to", dest="output_format", default="gt", choices=["gt", *formats], metavar="FORMAT",
                        help="Extension of the new format, gt or one of the above (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, metavar="DIR", help="By default, that of each original file")
    args = parser.parse_args(argv)
    setup_logging()

    paths = []
    for location in args.input:
        if not location.exists():
            parser.error(f"{location} does not exist")
        paths += [location] if location.is_file() else sorted(
            path for path in location.iterdir()
            if path.suffix[1:] in args.input_formats and path.suffix[1:] != args.output_format
        )
    if not paths:
        parser.error("There are no files to convert")
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)

    num_failures = 0
    for path in paths:
        try:
            logger.info(f"Saved {convert(path, args.output or path.parent, args.output_format)}")
        except Exception as e:
            logger.error(f"{path} was not converted. {type(e).__name__}: {e}")
            num_failures += 1
    if num_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
