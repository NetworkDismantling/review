"""The Python code of the authors of Network Entanglement, to compare it with the one of this package.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

``entanglement.py`` computes all the eigenvalues of the network without each of the nodes: it takes hours on
networks with a few thousand nodes. It has a function for each of the three values of beta of the paper.

The scores of equivalent nodes differ by the rounding, and their order is arbitrary. To compare it, here they are
tied as in the method.
"""
import logging
import sys
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from graph_tool import Graph

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.laplacian import laplacian_eigenvectors, simple_adjacency
from network_dismantling.common.logging.pipe import LogPipe
from network_dismantling.common.scores import tie_scores
from network_dismantling.multiscale_entanglement.entanglement import (
    beta_large,
    beta_mid,
    beta_small,
    rounding_error,
)

FUNCTIONS = {beta_small: "entanglement_small", beta_mid: "entanglement_mid", beta_large: "entanglement_large"}


@dismantler_wrapper
def network_entanglement(network: Graph,
                         beta: float,
                         timeout: float | None = None,
                         logger: logging.Logger = logging.getLogger("dummy"),
                         **kwargs) -> np.ndarray:
    """Run the program. The arguments are those of the method, plus ``timeout`` in seconds.

    Raises:
        ValueError: If beta is not one of the values of the authors.
        subprocess.CalledProcessError: If the program fails.
        subprocess.TimeoutExpired: If the program takes too long.
    """
    if beta not in FUNCTIONS:
        raise ValueError(f"The program of the authors only has these values of beta: {', '.join(map(str, FUNCTIONS))}")

    # Without the self-loops, which do not change the components
    matrix = simple_adjacency(network)
    with TemporaryDirectory() as folder, LogPipe(logger=logger, level=logging.DEBUG) as output:
        edges_file, scores_file = Path(folder, "edges.npy"), Path(folder, "scores.npy")
        np.save(edges_file, np.transpose(matrix.nonzero()))
        run(
            [sys.executable, "-m", __name__, FUNCTIONS[beta], str(network.num_vertices()), edges_file, scores_file],
            stdout=output, stderr=output, check=True, timeout=timeout,
        )
        scores = np.load(scores_file)

    eigenvalues, _ = laplacian_eigenvectors(matrix)
    time_scale = -np.log(beta) / eigenvalues[eigenvalues > 1e-12][0]

    return tie_scores(scores, rounding_error(time_scale, eigenvalues[-1]))


ORIGINALS = {"network_entanglement": network_entanglement}
