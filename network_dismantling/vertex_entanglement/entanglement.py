"""Vertex entanglement: how much the spectral entropy of a network can decrease if a node and its neighbors blend.

For each node, the edges among it and its neighbors are replaced by a clique, over which their total weight is
spread evenly. The entropy of the new network is compared with that of the original one at many time scales, and
the lowest difference is the entanglement of the node.

The eigenvalues of the new networks are not computed, but approximated to the first order: if the Laplacian matrix
changes by D, the eigenvalue of the eigenvector u changes by u'Du. When many eigenvectors have the same eigenvalue,
these changes depend on which of them the linear algebra library returns.
"""
from concurrent.futures import ThreadPoolExecutor
from logging import Logger, getLogger

import numpy as np
from graph_tool import Graph
from graph_tool.spectral import adjacency
from graph_tool.structure import label_components
from scipy.sparse import csr_array, eye_array, triu
from threadpoolctl import threadpool_limits

# Rows of the arrays that are processed together. The arrays of a block fit in the cache of the processor
BLOCK_SIZE = 64


def simple_adjacency(network: Graph) -> csr_array:
    """Return the adjacency matrix, without the self-loops and with one edge for the parallel ones."""
    matrix = csr_array(adjacency(network))
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    matrix.data[:] = 1

    return matrix


def time_scales(smallest_eigenvalue: float) -> np.ndarray:
    """Return the time scales, given the smallest eigenvalue of the Laplacian that is not 0."""
    middle = 5 / smallest_eigenvalue

    return np.concatenate([
        np.linspace(0, middle, 100)[:-1],
        np.linspace(middle, 2 * middle, 100),
    ])


def spectral_entropy(eigenvalues: np.ndarray, time_scale: float) -> np.ndarray:
    """Return the spectral entropy in bits, for each row of eigenvalues.

    The approximate eigenvalues may be negative, and their exponential may overflow. The largest exponent is thus
    subtracted from all of them, which does not change the entropy.
    """
    exponents = -time_scale * eigenvalues
    exponents -= exponents.max(axis=-1, keepdims=True)
    weights = np.exp(exponents)
    total = weights.sum(axis=-1)

    return (np.log(total) - (weights * exponents).sum(axis=-1) / total) / np.log(2)


def approximate_eigenvalues(matrix: csr_array,
                            eigenvalues: np.ndarray,
                            eigenvectors: np.ndarray,
                            ) -> np.ndarray:
    """Return the eigenvalues of the network of each node, one row for each of them.

    Only the edges among the node and its neighbors change. The new ones have weight w and join all the pairs of
    these k + 1 nodes: their contribution to u'Du is w ((k + 1) sum(u^2) - sum(u)^2), where the sums are over these
    nodes. Each edge (a, b) that they replace contributes with -(u_a - u_b)^2.

    Args:
        matrix: The adjacency matrix of a simple network.
        eigenvalues: The eigenvalues of its Laplacian.
        eigenvectors: The eigenvectors, one for each column.
    """
    num_nodes = matrix.shape[0]
    near = csr_array(matrix + eye_array(num_nodes))  # The node and its neighbors
    sources, targets = triu(matrix, k=1).nonzero()
    replaced = csr_array(near[:, sources].multiply(near[:, targets]))  # A row for each node, a column for each edge

    sizes = near.sum(axis=1)
    num_replaced = replaced.sum(axis=1)
    # The network does not change if the edges are already a clique. This is also the case of the isolated nodes
    changed = np.flatnonzero(num_replaced < sizes * (sizes - 1) / 2)
    near, replaced, sizes = near[changed], replaced[changed], sizes[changed, None]
    new_weights = 2 * num_replaced[changed, None] / (sizes * (sizes - 1))

    result = np.tile(eigenvalues, (num_nodes, 1))
    for start in range(0, num_nodes, BLOCK_SIZE):
        block = slice(start, start + BLOCK_SIZE)
        vectors = eigenvectors[:, block]
        added = new_weights * (sizes * (near @ vectors ** 2) - (near @ vectors) ** 2)
        removed = replaced @ (vectors[sources] - vectors[targets]) ** 2
        result[changed, block] += added - removed

    return result


def vertex_entanglement_scores(network: Graph,
                               num_threads: int = 1,
                               logger: Logger = getLogger("dummy"),
                               ) -> np.ndarray:
    """Return the entanglement of each node. It is never larger than 0, the difference at the first time scale.

    Args:
        network: An undirected network. Self-loops and parallel edges are ignored.
        num_threads: Threads used for the entropies. The result does not depend on it.
        logger: Logger instance.
    """
    matrix = simple_adjacency(network)
    num_nodes = network.num_vertices()
    num_components = len(label_components(network)[1])
    if num_components == num_nodes:
        return np.zeros(num_nodes)  # There are no edges

    # With more threads, the eigenvectors would depend on their number
    with threadpool_limits(1):
        eigenvalues, eigenvectors = np.linalg.eigh(np.diag(matrix.sum(axis=1)) - matrix.toarray())
    logger.debug(f"Eigenvectors computed. There are {num_components} components")

    new_eigenvalues = approximate_eigenvalues(matrix, eigenvalues, eigenvectors)
    # There is an eigenvalue equal to 0 for each component
    scales = time_scales(eigenvalues[num_components])
    entropies = [spectral_entropy(eigenvalues, scale) for scale in scales]

    def lowest_difference(start: int) -> np.ndarray:
        block = new_eigenvalues[start:start + BLOCK_SIZE]

        return np.min(
            [spectral_entropy(block, scale) - entropy for scale, entropy in zip(scales, entropies)],
            axis=0,
        )

    with ThreadPoolExecutor(num_threads) as executor:
        return np.concatenate(list(executor.map(lowest_difference, range(0, num_nodes, BLOCK_SIZE))))
