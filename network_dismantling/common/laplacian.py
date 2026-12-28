"""Eigenvectors of the Laplacian matrix of a network, for the methods based on its spectrum."""
from typing import Tuple

import numpy as np
from graph_tool import Graph
from graph_tool.spectral import adjacency
from scipy.sparse import csr_array
from threadpoolctl import threadpool_limits


def simple_adjacency(network: Graph) -> csr_array:
    """Return the adjacency matrix, without the self-loops and with one edge for the parallel ones."""
    matrix = csr_array(adjacency(network))
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    matrix.data[:] = 1

    return matrix


def laplacian_eigenvectors(matrix: csr_array) -> Tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues of the Laplacian in ascending order, and the eigenvectors as columns.

    One thread is used: with more of them, the rounding and the eigenvectors would depend on their number.

    Args:
        matrix: The adjacency matrix. See :func:`simple_adjacency`.
    """
    with threadpool_limits(1):
        return np.linalg.eigh(np.diag(matrix.sum(axis=1)) - matrix.toarray())
