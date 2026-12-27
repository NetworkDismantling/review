"""The C code of the authors of Explosive Immunization, to compare it with the one in ``native/``.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

The code is by Pau Clusella, Peter Grassberger, Francisco J. Pérez-Reche and Antonio Politi, with some
changes: files and parameters, with the seed, are arguments, the order of the nodes is saved, node 0 is
always among the last candidates, and a variable that was read before being set starts from 0. The seed was the
current time. The random numbers are those of ``std::mt19937``, and no longer of the C library, that gives
different ones on each system. The highest one is skipped: with it, the program reads out of its arrays.

The size of the LCC at which sigma 2 replaces sigma 1 is also an argument. Here it is always the square root of
the number of nodes, as in the program of the authors.
"""
import logging
import sys
from math import isqrt
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from graph_tool import Graph
from graph_tool.generation import remove_parallel_edges, remove_self_loops

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.logging.pipe import LogPipe
from network_dismantling.common.reinsertion import removal_scores

_FOLDER = Path(__file__).resolve().parent


@dismantler_wrapper
def explosive_immunization(network: Graph,
                           sigma: int,
                           candidates: int,
                           seed: int,
                           timeout: float | None = None,
                           logger: logging.Logger = logging.getLogger("dummy"),
                           **kwargs) -> np.ndarray:
    """Compile and run the program. The arguments are those of the method, plus ``timeout`` in seconds.

    Raises:
        subprocess.CalledProcessError: If the compilation or the program fail.
        subprocess.TimeoutExpired: If the program takes too long.
    """
    # The effective degree would count them
    remove_parallel_edges(network)
    remove_self_loops(network)

    with (
        TemporaryDirectory() as folder,
        LogPipe(logger=logger, level=logging.DEBUG) as output,
    ):
        network_file, removals_file = Path(folder, "network"), Path(folder, "removals")
        with network_file.open("w") as file:
            file.write(f"{network.num_vertices()}\n")
            np.savetxt(file, network.get_edges(), fmt="%d")

        run(["make", f"PREFIX={sys.prefix}"], cwd=_FOLDER, stdout=output, stderr=output, check=True)
        run(
            [
                _FOLDER / "exploimmun",
                str(candidates), network_file, removals_file, str(isqrt(network.num_vertices())), str(sigma),
                Path(folder, "threshold_conditions"), str(seed),
            ],
            stdout=output, stderr=output, check=True, timeout=timeout,
        )
        removed = np.array(removals_file.read_text().split(), dtype=np.int64)

    return removal_scores(network, removed, reinserted=[], order="original")


ORIGINALS = {"ExplosiveImmunization": explosive_immunization}
