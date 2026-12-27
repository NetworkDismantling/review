"""The C++ code of the authors of GND, to compare it with the one in ``native/``.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

``GND.cpp`` is by Xiao-Long Ren, Niels Gleinig, Dirk Helbing and Nino Antulov-Fantulin, with some changes:
files and parameters, with the seed, are arguments, some functions are faster, and the program stops when it
cannot split a component. The random engine is ``std::mt19937``, as in the current version of the authors: they
say that it is needed to reproduce the results of their paper.
"""
import logging
import sys
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from graph_tool import Graph

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.logging.pipe import LogPipe

_FOLDER = Path(__file__).resolve().parent


@dismantler_wrapper
def gnd(network: Graph,
        stop_condition: int,
        seed: int,
        timeout: float | None = None,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs) -> np.ndarray:
    """Compile and run the program. The arguments are those of the method, plus ``timeout`` in seconds.

    Raises:
        subprocess.CalledProcessError: If the compilation or the program fail.
        subprocess.TimeoutExpired: If the program takes too long.
    """
    with (
        TemporaryDirectory() as folder,
        LogPipe(logger=logger, level=logging.DEBUG) as output,
    ):
        network_file, removals_file = Path(folder, "network"), Path(folder, "removals")
        # The IDs of the nodes start from 1
        np.savetxt(network_file, network.get_edges() + 1, fmt="%d")

        run(["make", f"PREFIX={sys.prefix}"], cwd=_FOLDER, stdout=output, stderr=output, check=True)
        run(
            [
                _FOLDER / "GND",
                "--NetworkFile", network_file,
                "--IDFile", removals_file,
                "--NodeNum", str(network.num_vertices()),
                "--TargetSize", str(stop_condition),
                "--RemoveStrategy", "3",  # Unit costs
                "--Seed", str(seed),
            ],
            stdout=output, stderr=output, check=True, timeout=timeout,
        )
        removed = np.array(removals_file.read_text().split(), dtype=np.int64) - 1

    scores = np.zeros(network.num_vertices(), dtype=np.int64)
    scores[removed] = np.arange(len(removed), 0, -1)

    return scores


ORIGINALS = {"GND": gnd}
