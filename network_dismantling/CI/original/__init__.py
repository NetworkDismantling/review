"""The C code of the authors of Collective Influence, to compare it with the one in ``native/``.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

``CI_HEAP.c`` comes from https://github.com/makselab/Collective-Influence, with the changes needed to use
it here: the target size of the LCC is an argument and is checked after every removal, instead of being
1% of the nodes and checked every 1% of the removals, and the nodes are written to the given file.
"""
import logging
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from graph_tool import Graph
from graph_tool.generation import remove_parallel_edges, remove_self_loops

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.logging.pipe import LogPipe

_FOLDER = Path(__file__).resolve().parent


@dismantler_wrapper
def collective_influence(network: Graph,
                         l: int,
                         stop_condition: int,
                         timeout: float | None = None,
                         logger: logging.Logger = logging.getLogger("dummy"),
                         **kwargs) -> np.ndarray:
    """Compile and run the program. The arguments are those of the method, plus ``timeout`` in seconds.

    Raises:
        subprocess.CalledProcessError: If the compilation or the program fail.
        subprocess.TimeoutExpired: If the program takes too long.
    """
    # The program does not support them. They do not change the components
    remove_parallel_edges(network)
    remove_self_loops(network)

    with (
        TemporaryDirectory() as folder,
        LogPipe(logger=logger, level=logging.DEBUG) as output,
    ):
        network_file, removals_file = Path(folder, "network"), Path(folder, "removals")
        # Adjacency list. The IDs of the nodes start from 1
        with network_file.open("w") as file:
            for vertex in network.iter_vertices():
                neighbors = sorted(network.iter_out_neighbors(vertex))
                file.write(" ".join(str(node + 1) for node in [vertex, *neighbors]) + "\n")

        run(["make"], cwd=_FOLDER, stdout=output, stderr=output, check=True)
        run(
            [_FOLDER / "CI", network_file, str(l), str(stop_condition), removals_file],
            stdout=output, stderr=output, check=True, timeout=timeout,
        )
        removed = np.loadtxt(removals_file, dtype=np.int64, ndmin=2, usecols=1)[:, 0] - 1

    scores = np.zeros(network.num_vertices(), dtype=np.int64)
    scores[removed] = np.arange(len(removed), 0, -1)

    return scores


ORIGINALS = {"CollectiveInfluence": collective_influence}
