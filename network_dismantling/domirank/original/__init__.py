"""The code of the authors of DomiRank, to compare it with the one of this package. See the NOTICE file.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

``domirank.py`` follows the dynamics step by step, with single precision numbers, until the scores change little or for
1000 steps at most. The method solves the equation of the stationary state instead. The scores are nearly the same, but
nodes with close ones may be swapped. The two are far from each other only near the limit of ``sigma``, where the
dynamics is slow.
"""
import logging

import numpy as np
from graph_tool import Graph
from scipy.sparse import csr_array

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.laplacian import simple_adjacency
from network_dismantling.domirank.domirank import lowest_eigenvalue
from network_dismantling.domirank.original.domirank import domirank as program


# Not with the name of the method, that is the one of the file of the authors
@dismantler_wrapper
def run_program(network: Graph,
                sigma: float,
                logger: logging.Logger = logging.getLogger("dummy"),
                **kwargs) -> np.ndarray:
    """Run the function of the authors, with its default settings. It is in this process, and always ends in 1000 steps.

    The highest competition comes from the same eigenvalue as in the method. The authors have a function for it too, but
    its result depends on the settings: with those of their example, it was less than half of the right one on 17 of 46
    networks of the review. With the default ones, it was always within 20%.

    Args:
        network: The network.
        sigma: As in the method.
        logger: Logger instance.
        **kwargs: Ignored, ``timeout`` included.
    """
    matrix = csr_array(simple_adjacency(network))
    if matrix.nnz == 0:
        return np.zeros(network.num_vertices())

    converged, scores = program(matrix, sigma / abs(lowest_eigenvalue(matrix.astype(float))))
    if not converged:
        logger.warning(f"The program of the authors reports that DomiRank does not converge with sigma {sigma}")

    return scores.astype(float)


ORIGINALS = {"domirank": run_program}
# Why the removals may be different, although the method is the same
APPROXIMATE = {
    "domirank": "the program of the authors stops before the exact solution. Nodes with close scores may be swapped, "
                "and the results differ more when sigma is over 0.9",
}
