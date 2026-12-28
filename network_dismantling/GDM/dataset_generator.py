#   This file is part of GDM (Graph Dismantling with Machine learning),
#   proposed in the paper "Machine learning dismantling and
#   early-warning signals of disintegration in complex systems"
#   by M. Grassia, M. De Domenico and G. Mangioni.
#
#   GDM is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   GDM is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with GDM.  If not, see <http://www.gnu.org/licenses/>.

"""Compute the training targets: how often each node is in the best attacks to a small network.

All the combinations of nodes are tried, hence the networks can only have a few tens of nodes.
"""
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Optional

import numpy as np
from graph_tool import Graph

from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dataset_providers import find_networks, load_network, network_name
from network_dismantling.GDM._native import best_attacks


def best_attack_frequencies(
        network: Graph,
        stop_condition: Optional[int] = None,
        removals_num: Optional[int] = None,
) -> np.ndarray:
    """Return the fraction of the best attacks that contain each vertex.

    The best attacks are the combinations of ``removals_num`` vertices that leave the smallest LCC.
    If that number is not given, it is the lowest that brings the LCC to ``stop_condition``.

    Args:
        network: Undirected network.
        stop_condition: Target size of the LCC.
        removals_num: Number of vertices to remove, instead of a target.

    Raises:
        ValueError: Unless exactly one between ``stop_condition`` and ``removals_num`` is given, or if
            the network has more than 64 vertices.
    """
    if (stop_condition is None) == (removals_num is None):
        raise ValueError("Either the target size of the LCC or the number of removals is needed")

    graph = to_core_graph(network)
    sizes = range(network.num_vertices() + 1) if removals_num is None else [removals_num]
    for size in sizes:
        lcc_size, num_attacks, occurrences = best_attacks(graph, size)
        if stop_condition is not None and lcc_size <= stop_condition:
            break

    return occurrences / num_attacks


def add_target(path: Path, output: Path, threshold: Optional[Decimal], removals_num: Optional[int]) -> Path:
    """Copy a network, with the target as a vertex property.

    Args:
        path: File of the network.
        output: Directory of the copy.
        threshold: Target size of the LCC, as a fraction. The property is called e.g. ``t_0.18``.
        removals_num: Number of removals, if there is no threshold. The property is called e.g. ``k_4``.
    """
    network = load_network(path)
    if removals_num is None:
        name = f"t_{threshold}"
        values = best_attack_frequencies(
            network, stop_condition=int((network.num_vertices() * threshold).to_integral_value("ROUND_CEILING"))
        )
    else:
        name = f"k_{removals_num}"
        values = best_attack_frequencies(network, removals_num=removals_num)

    network.vertex_properties[name] = network.new_vertex_property("double", vals=values)
    output_path = output / f"{network_name(path)}.gt"
    network.save(str(output_path))

    return output_path


def main(args: argparse.Namespace, logger: logging.Logger = logging.getLogger("dummy")) -> None:
    paths = find_networks([args.location], args.filter)
    args.output.mkdir(parents=True, exist_ok=True)

    add_target_to = partial(
        add_target, output=args.output, threshold=args.threshold, removals_num=args.removals_num,
    )
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as executor:
        for path in executor.map(add_target_to, paths):
            logger.info(f"Saved {path}")


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s :: %(levelname)-8s :: %(message)s", level=logging.INFO)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-l", "--location", type=Path, required=True, help="Directory of the networks")
    parser.add_argument("-F", "--filter", default=["*"], nargs="+", help="Filter on the names of the networks")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Directory where the networks are saved, with the target as a vertex property")
    parser.add_argument("-j", "--jobs", type=int, default=1, help="Number of networks to process together")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("-t", "--threshold", type=Decimal, default=Decimal("0.18"),
                        help="Target size of the LCC, as a fraction of the network (default: %(default)s)")
    target.add_argument("-k", "--removals_num", type=int, help="Number of nodes to remove, instead of a threshold")

    args = parser.parse_args()
    if args.output.resolve() == args.location.resolve():
        parser.error("The output directory must not be the one of the original networks.")

    main(args, logger=logging.getLogger(__name__))
