"""DomiRank: how much each node dominates its neighbors.

The score G of the nodes is the stationary state of a dynamics where each node competes with its neighbors
(Engsig et al., 2024, https://doi.org/10.1038/s41467-023-44257-0). It solves the linear system

    (I + s A) G = s A 1

where A is the adjacency matrix and s the level of competition. The dynamics converges if s is lower than 1 / |l|,
where l is the lowest eigenvalue of A. The matrix of the system is then symmetric and positive definite: the conjugate
gradient finds the solution with a few hundred products by A, even when s is near that limit.
"""
from logging import Logger, getLogger

import numpy as np
from graph_tool import Graph
from scipy.sparse import csr_array
from scipy.sparse.linalg import LinearOperator, cg, eigsh
from threadpoolctl import threadpool_limits

from network_dismantling.common.laplacian import simple_adjacency
from network_dismantling.common.scores import tie_scores

# Networks up to this size use the dense eigenvalues, that need no starting vector
MAX_DENSE_NODES = 200
# The system is solved with this precision, and then again for what is left: the error is then close to the rounding
PRECISION = 1e-8
NUM_SOLUTIONS = 2
# Difference between tied nodes, in units of the rounding of the highest score. The scores of nodes with the same
# position in the network differed by less than 6 on all the networks tried
TIE_TOLERANCE = 100


def lowest_eigenvalue(matrix: csr_array) -> float:
    """Return the lowest eigenvalue of a symmetric matrix.

    Raises:
        scipy.sparse.linalg.ArpackNoConvergence: If it is not found.
    """
    num_nodes = matrix.shape[0]
    if num_nodes <= MAX_DENSE_NODES:
        return float(np.linalg.eigvalsh(matrix.toarray())[0])

    # Always the same, so that the result is too. A constant vector would never find the eigenvalue of a regular network
    generator = np.random.default_rng(0)
    [eigenvalue] = eigsh(
        matrix, k=1, which="SA", v0=generator.random(num_nodes), rng=generator, return_eigenvectors=False,
    )

    return float(eigenvalue)


def domirank_scores(network: Graph, sigma: float, logger: Logger = getLogger("dummy")) -> np.ndarray:
    """Return the DomiRank of each node.

    One thread is used: with more of them, the rounding would depend on their number.

    Args:
        network: An undirected network. Self-loops and parallel edges are ignored.
        sigma: The level of competition, as a fraction of the highest one for which the dynamics converges. Between 0
            and 1, both excluded. Near 0, the scores are proportional to the degree.
        logger: Logger instance.

    Raises:
        ValueError: If ``sigma`` is not valid.
        RuntimeError: If the solution is not found.
    """
    if not 0 < sigma < 1:
        raise ValueError(f"sigma must be between 0 and 1, both excluded, and not {sigma}")

    matrix = simple_adjacency(network).astype(float)
    num_nodes = matrix.shape[0]
    if matrix.nnz == 0:
        return np.zeros(num_nodes)

    with threadpool_limits(1):
        eigenvalue = lowest_eigenvalue(matrix)
        competition = sigma / abs(eigenvalue)
        logger.debug(f"Lowest eigenvalue: {eigenvalue}. Competition: {competition}")

        system = LinearOperator(matrix.shape, matvec=lambda x: x + competition * (matrix @ x), dtype=float)
        target = competition * matrix.sum(axis=1)
        scores = np.zeros(num_nodes)
        for _ in range(NUM_SOLUTIONS):
            correction, failed = cg(system, target - system @ scores, rtol=PRECISION)
            if failed:
                raise RuntimeError(f"The DomiRank with sigma {sigma} was not found")
            scores += correction

    return tie_scores(scores, TIE_TOLERANCE * np.finfo(float).eps * np.abs(scores).max())
