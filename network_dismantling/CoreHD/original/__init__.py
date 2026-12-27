"""The C++ code of the authors of CoreHD, to compare it with the one in ``native/``.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

``TAbyTwoCoreV01.cpp`` and ``zhjrandom.h`` are by Pan Zhang and Hai-Jun Zhou, with the changes needed to
use them here: files and parameters are arguments, and the nodes are written in reverse order of deletion,
as in ``AttackEffect()``, instead of by index.

A node that is put back when all its neighbors are removed gets no component label, and those put back
next to it later do not count it. The components can then be larger than the program believes, and the
result differs from that of ``native/``. It is rare: with a target of 10% of the nodes it happened in one
of the 69 real networks tried (wordnet-words, 9857 removals instead of 9827).
"""
import logging
import sys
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
def core_hd(network: Graph,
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
        with network_file.open("w") as file:
            file.write(f"{network.num_vertices()} {network.num_edges()}\n")
            # The IDs of the nodes start from 1
            np.savetxt(file, network.get_edges() + 1, fmt="%d")

        run(["make", f"PREFIX={sys.prefix}"], cwd=_FOLDER, stdout=output, stderr=output, check=True)
        run(
            [
                _FOLDER / "coreHD",
                "--NetworkFile", network_file,
                "--VertexNumber", str(network.num_vertices()),
                "--EdgeNumber", str(network.num_edges()),
                "--Csize", str(stop_condition),
                "--Afile", removals_file,
                "--FVSfile", Path(folder, "feedback"),
                "--Timefile", Path(folder, "time"),
            ],
            stdout=output, stderr=output, check=True, timeout=timeout,
        )
        # The first line has their number, and the second is empty. The last removal comes first
        removed = np.array(removals_file.read_text().split()[2:], dtype=np.int64)[::-1] - 1

    scores = np.zeros(network.num_vertices(), dtype=np.int64)
    scores[removed] = np.arange(len(removed), 0, -1)

    return scores


ORIGINALS = {"CoreHD": core_hd}
