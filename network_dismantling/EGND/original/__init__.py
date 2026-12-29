"""The C++ code of the authors of EGND, to compare it with the one in ``GND/native/``.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

``EnsembleGND.cpp`` is by Xiao-Long Ren and Nino Antulov-Fantulin. The only changes are those needed to use it
here: the parameters are in a separate file, and the networks can have several components. It writes the
removals of each run, and tells which is the shortest. ``EnsembleGNDR.cpp`` is their reinsertion: it is here for
reference only.
"""
import logging
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from graph_tool import Graph

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.logging.pipe import LogPipe
from network_dismantling.GND.python_interface import AUTHORS_SEED

_FOLDER = Path(__file__).resolve().parent

_CONFIG = """\
const int NODE_NUM = {num_nodes};
const char* FILE_NET = "{folder}/network";
const char* FILE_ID = "{folder}/removals_";
const char* FILE_PLOT = "";
const char* FILE_SEED = "{folder}/seeds";
const int TARGET_SIZE = {stop_condition};
const int REMOVE_STRATEGY = 3;  // Unit costs
const int PLOT_SIZE = {num_nodes} + 1;  // Never
int C = {runs};
"""


@dismantler_wrapper
def egnd(network: Graph,
         stop_condition: int,
         runs: int = 1000,
         seed: int = AUTHORS_SEED,
         timeout: float | None = None,
         logger: logging.Logger = logging.getLogger("dummy"),
         **kwargs) -> np.ndarray:
    """Compile and run the program. The arguments are those of the method, plus ``timeout`` in seconds.

    Raises:
        ValueError: If the seed is not the one of the program, that cannot be changed.
        subprocess.CalledProcessError: If the compilation or the program fail.
        subprocess.TimeoutExpired: If the program takes too long. It never ends if it cannot split a component.
    """
    if seed != AUTHORS_SEED:
        raise ValueError(f"The program of the authors only has the seed {AUTHORS_SEED}")
    removed = min(
        run_ensemble(network, stop_condition, runs=runs, timeout=timeout, logger=logger),
        key=len,
    )

    scores = np.zeros(network.num_vertices(), dtype=np.int64)
    scores[removed] = np.arange(len(removed), 0, -1)

    return scores


def run_ensemble(network: Graph,
                 stop_condition: int,
                 runs: int,
                 timeout: float | None = None,
                 logger: logging.Logger = logging.getLogger("dummy")) -> list[np.ndarray]:
    """Return the removals of each run, in order. See :func:`egnd`."""
    with (
        TemporaryDirectory() as folder,
        LogPipe(logger=logger, level=logging.DEBUG) as output,
    ):
        # The IDs of the nodes start from 1
        np.savetxt(Path(folder, "network"), network.get_edges() + 1, fmt="%d")
        Path(folder, "config.h").write_text(
            _CONFIG.format(num_nodes=network.num_vertices(), folder=folder, stop_condition=stop_condition, runs=runs)
        )

        run(["make", f"CONFIG={folder}", f"{folder}/EnsembleGND"], cwd=_FOLDER, stdout=output, stderr=output,
            check=True)
        run([Path(folder, "EnsembleGND")], stdout=output, stderr=output, check=True, timeout=timeout)

        return [
            np.array(Path(folder, f"removals_{i}.txt").read_text().split(), dtype=np.int64) - 1
            for i in range(runs)
        ]


ORIGINALS = {"EGND": egnd}
