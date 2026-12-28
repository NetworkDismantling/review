"""Network entanglement: how much the spectral entropy of a network changes if a node is detached with its edges.

The definition needs the eigenvalues of the network without each of the nodes. They are not computed: the entropy
only depends on the traces of exp(-tL) and of tL exp(-tL), where L is the Laplacian matrix and t the time scale.
The change of the traces is computed instead, from the eigenvectors of the whole network.

- On the eigenvalues, that are not negative, both functions are sums of a few terms c / (z + x), whose error is
  close to the rounding (Trefethen, Weideman and Schmelzer, 2006, https://doi.org/10.1007/s10543-006-0077-9).
- Detaching a node with k edges subtracts from L a matrix of rank k. The change of the trace of the inverse of
  z + tL is then found with a matrix of size k (Woodbury formula).
"""
from concurrent.futures import ThreadPoolExecutor
from logging import Logger, getLogger
from typing import Iterator, NamedTuple, Tuple

import numpy as np
from graph_tool import Graph
from graph_tool.structure import label_components
from scipy.sparse import csr_array
from threadpoolctl import threadpool_limits

from network_dismantling.common.laplacian import laplacian_eigenvectors, simple_adjacency

# Beta values
beta_small = 0.9
beta_mid = 0.33
beta_large = 0.01

# Terms of the sums that approximate the two functions. Half of them are the conjugates of the others. With 28 the
# error is lower than 1e-13 for all the eigenvalues
NUM_TERMS = 28
# Pairs of edges that are processed together, for products that fit in the cache of the processor
PAIRS_PER_BLOCK = 256
# Numbers that a matrix with a row for each pair of edges can have. Beyond, it is computed in more steps
MAX_ENTRIES = 2 ** 25


class Traces(NamedTuple):
    """Trace of exp(-tL), and of tL exp(-tL)."""

    exponential: np.ndarray
    product: np.ndarray

    def entropy(self) -> np.ndarray:
        """Return the spectral entropy, in bits."""
        return (np.log(self.exponential) + self.product / self.exponential) / np.log(2)


def rational_terms(number: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return z, a and b such that exp(-x) is the sum of a / (z + x), and x exp(-x) that of b / (z + x), for x >= 0.

    They are the points and the weights of the trapezoidal rule, on the curve of the complex plane that is the best
    for this number of points. Only the real part of the sums must be used: the terms with the conjugates are
    left out, and the others are doubled.
    """
    angles = (2 * np.arange(number // 2) + 1) * np.pi / number
    tangents = np.tan(0.6407 * angles)
    points = number * (0.5017 * angles / tangents - 0.6122 + 0.2645j * angles)
    derivatives = number * (
        0.5017 / tangents - 0.5017 * 0.6407 * angles / np.sin(0.6407 * angles) ** 2 + 0.2645j
    )
    weights = 2 * derivatives * np.exp(points) / (1j * number)

    return points, weights, -weights * points


def star_traces(num_leaves: np.ndarray, time_scale: float) -> Traces:
    """Return the traces of a star. Its eigenvalues are 0, 1 for each leaf but one, and the number of nodes."""
    ones = (num_leaves - 1) * np.exp(-time_scale)
    largest = time_scale * (num_leaves + 1.0)

    return Traces(1 + ones + np.exp(-largest), ones * time_scale + largest * np.exp(-largest))


def _same_degree_blocks(degrees: np.ndarray) -> Iterator[np.ndarray]:
    """Group the nodes with the same degree, but the isolated ones."""
    for degree in np.unique(degrees[degrees > 0]):
        nodes = np.flatnonzero(degrees == degree)
        size = max(1, PAIRS_PER_BLOCK // (degree * (degree + 1) // 2))
        yield from (nodes[start:start + size] for start in range(0, len(nodes), size))


def detached_traces(matrix: csr_array,
                    eigenvalues: np.ndarray,
                    eigenvectors: np.ndarray,
                    time_scale: float,
                    num_threads: int = 1,
                    ) -> Traces:
    """Return the traces of the network without each of the nodes.

    Args:
        matrix: The adjacency matrix of a simple network.
        eigenvalues: The eigenvalues of its Laplacian.
        eigenvectors: The eigenvectors, one for each column.
        time_scale: The time scale t.
        num_threads: How many groups of nodes are processed together. The result does not depend on it.
    """
    exponents = time_scale * eigenvalues
    points, *weights = rational_terms(NUM_TERMS)
    inverses = 1 / (points + exponents[:, None])
    # A row for each eigenvalue, a column for each term
    first, second = time_scale * inverses, time_scale * inverses ** 2

    def changes(nodes: np.ndarray) -> np.ndarray:
        """Return the changes of the two traces, for nodes with the same degree."""
        neighbors = np.array([matrix.indices[matrix.indptr[node]:matrix.indptr[node + 1]] for node in nodes])
        degree = neighbors.shape[1]
        # The matrix subtracted from L is the product of this one and its transpose, for each node
        edges = eigenvectors[neighbors] - eigenvectors[nodes, None]
        rows, columns = np.triu_indices(degree)

        def edge_products(factors: np.ndarray) -> np.ndarray:
            """Return edges @ diag(f) @ edges.T, for each node and each column f of the factors."""
            num_factors = factors.shape[1]
            factors = np.hstack([factors.real, factors.imag])
            upper = np.empty((len(nodes), len(rows), 2 * num_factors))
            for start in range(0, len(rows), PAIRS_PER_BLOCK):
                block = slice(start, start + PAIRS_PER_BLOCK)
                pairs = edges[:, rows[block]] * edges[:, columns[block]]
                upper[:, block] = (pairs.reshape(-1, len(factors)) @ factors).reshape(len(nodes), -1, 2 * num_factors)
            values = (upper[..., :num_factors] + 1j * upper[..., num_factors:]).swapaxes(1, 2)
            products = np.empty((len(nodes), num_factors, degree, degree), dtype=complex)
            products[..., rows, columns] = products[..., columns, rows] = values

            return products

        result = np.zeros((2, len(nodes)))
        step = max(1, MAX_ENTRIES // (len(nodes) * len(rows) * 4))
        for start in range(0, len(points), step):
            terms = slice(start, start + step)
            products = edge_products(np.hstack([first[:, terms], second[:, terms]]))
            products_first, products_second = np.split(products, 2, axis=1)
            traces = np.trace(np.linalg.solve(np.eye(degree) - products_first, products_second), axis1=2, axis2=3)
            result += [(traces @ weight[terms]).real for weight in weights]

        return result

    blocks = list(_same_degree_blocks(np.diff(matrix.indptr)))
    exponentials = np.exp(-exponents)
    # The detached node is still there, with eigenvalue 0: its exponential is 1
    traces = Traces(
        np.full(len(exponents), exponentials.sum() - 1),
        np.full(len(exponents), (exponents * exponentials).sum()),
    )
    # The limit must be set by each thread, because OpenMP has a limit for each of them
    with ThreadPoolExecutor(num_threads, initializer=threadpool_limits, initargs=(1,)) as executor:
        for nodes, (exponential, product) in zip(blocks, executor.map(changes, blocks)):
            traces.exponential[nodes] += exponential
            traces.product[nodes] += product

    return traces


def tie_scores(scores: np.ndarray, tolerance: float) -> np.ndarray:
    """Give the same score to the nodes whose scores only differ by the rounding.

    Equivalent nodes, e.g. the leaves of the same node, would otherwise have an arbitrary order.
    """
    order = np.argsort(scores, kind="stable")
    is_first = np.diff(scores[order], prepend=-np.inf) > tolerance
    tied = np.empty_like(scores)
    tied[order] = scores[order][is_first][np.cumsum(is_first) - 1]

    return tied


def rounding_error(time_scale: float, largest_eigenvalue: float) -> float:
    """Return a bound for the rounding error of the scores.

    The error of the eigenvalues is proportional to the largest one, and is multiplied by the time scale. The factor
    was measured by numbering the nodes in another way: the scores changed by less than 40 times the rest, on all
    the networks tried.
    """
    return 100 * np.finfo(float).eps * max(1.0, time_scale * largest_eigenvalue)


def entanglement(network: Graph,
                 beta: float,
                 num_threads: int = 1,
                 logger: Logger = getLogger("dummy"),
                 ) -> np.ndarray:
    """Return the entanglement of each node.

    Args:
        network: An undirected network. Self-loops and parallel edges are ignored.
        beta: Fraction that sets the time scale: it is left of the slowest exponential.
        num_threads: Threads to use. The result does not depend on it.
        logger: Logger instance.
    """
    matrix = simple_adjacency(network)
    num_nodes = network.num_vertices()
    num_components = len(label_components(network)[1])
    if num_components == num_nodes:
        return np.zeros(num_nodes)  # There are no edges

    eigenvalues, eigenvectors = laplacian_eigenvectors(matrix)
    eigenvalues[:num_components] = 0  # But for the rounding
    time_scale = -np.log(beta) / eigenvalues[num_components]
    logger.debug(f"The time scale is {time_scale}")

    exponents = time_scale * eigenvalues
    exponentials = np.exp(-exponents)
    entropy = Traces(exponentials.sum(), (exponents * exponentials).sum()).entropy()
    without_node = detached_traces(matrix, eigenvalues, eigenvectors, time_scale, num_threads)
    # The detached node and its edges are a star. The authors give it one leaf more
    star = star_traces(np.diff(matrix.indptr) + 1, time_scale)

    return tie_scores(
        without_node.entropy() + star.entropy() - entropy,
        rounding_error(time_scale, eigenvalues[-1]),
    )
