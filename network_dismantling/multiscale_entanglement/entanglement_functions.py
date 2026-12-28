"""Entanglement of the nodes of a network: how much its spectral entropy changes if they are detached."""
from concurrent.futures import ThreadPoolExecutor
from logging import Logger, getLogger
from typing import Tuple

import numpy as np
from graph_tool import Graph
from graph_tool.spectral import laplacian
from threadpoolctl import threadpool_limits

from network_dismantling.multiscale_entanglement.eigenvalues import symmetric_eigenvalues

# Beta values
beta_small = 0.9
beta_mid = 0.33
beta_large = 0.01

# Float zero threshold
zero_threshold = 10 ** -12
p_threshold = 10 ** -20


def get_entropy(eigenvalues: np.ndarray, beta: float) -> float:
    """Return the spectral entropy, given the sorted eigenvalues of the Laplacian."""
    p = np.exp(-beta * eigenvalues)
    p = p / np.sum(p)
    p = p[p > p_threshold]

    return np.sum(-p * np.log2(p))


def entropy_diff_time(eigenvalues: np.ndarray, beta: float) -> Tuple[float, float]:
    """Return the entropy of the network and the time scale, from the smallest eigenvalue that is not 0."""
    diff_time = eigenvalues[eigenvalues > zero_threshold][0]
    scaled_beta = -np.log(beta) / diff_time

    return get_entropy(eigenvalues, scaled_beta), scaled_beta


def star_laplacian(num_leaves: int) -> np.ndarray:
    """Return the Laplacian matrix of a star. The first node is the center."""
    matrix = np.eye(num_leaves + 1)
    matrix[0, :] = matrix[:, 0] = -1
    matrix[0, 0] = num_leaves

    return matrix


def remove_node(matrix: np.ndarray, node: int) -> np.ndarray:
    """Return the Laplacian matrix of a network without a node. The last node takes its place."""
    last = len(matrix) - 1
    kept = np.arange(last)
    if node < last:
        kept[node] = last

    reduced = matrix[np.ix_(kept, kept)]
    # The off-diagonal elements are the number of edges, with a minus sign
    reduced[np.diag_indices(last)] += matrix[kept, node]

    return reduced


def entanglement(G: Graph,
                 beta: float,
                 num_threads: int = 1,
                 logger: Logger = getLogger("dummy"),
                 ) -> np.ndarray:
    """Return the entanglement of each node.

    Args:
        G: The network.
        beta: Fraction that sets the time scale.
        num_threads: How many nodes are processed together. The result does not depend on it.
        logger: Logger instance.
    """
    matrix = laplacian(G).toarray()
    degrees = G.get_out_degrees(G.get_vertices())

    # With more threads for each matrix, the rounding would depend on their number. The limit must be set by
    # each thread, because OpenMP has a limit for each of them
    with ThreadPoolExecutor(num_threads, initializer=threadpool_limits, initargs=(1,)) as executor:
        entropy, scaled_beta = executor.submit(
            lambda: entropy_diff_time(symmetric_eigenvalues(matrix), beta)
        ).result()
        logger.debug(f"beta = {scaled_beta}")

        def entropy_of(laplacian_matrix: np.ndarray) -> float:
            return get_entropy(symmetric_eigenvalues(laplacian_matrix), scaled_beta)

        # The removed node and its edges are a star
        distinct_degrees, star_of = np.unique(degrees, return_inverse=True)
        star_entropies = list(executor.map(lambda degree: entropy_of(star_laplacian(degree + 1)), distinct_degrees))
        network_entropies = list(executor.map(lambda node: entropy_of(remove_node(matrix, node)), range(len(matrix))))

    return np.array(network_entropies) + np.array(star_entropies)[star_of] - entropy
