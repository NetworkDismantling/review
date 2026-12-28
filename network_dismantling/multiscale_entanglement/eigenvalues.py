"""Eigenvalues of many symmetric matrices, with more than one thread."""
import ctypes

import numpy as np
from scipy.linalg import LinAlgError, cython_lapack


def _lapack_function(name: str, num_arguments: int):
    """Return a function of the LAPACK of SciPy, whose arguments are all pointers."""
    capsule = cython_lapack.__pyx_capi__[name]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype, get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype, get_pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    signature = ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * num_arguments)

    return signature(get_pointer(capsule, get_name(capsule)))


_dsyevr = _lapack_function("dsyevr", 21)


def symmetric_eigenvalues(matrix: np.ndarray) -> np.ndarray:
    """Return the eigenvalues of a symmetric matrix, in ascending order.

    The values are the same as those of ``scipy.linalg.eigvalsh``, to the last bit: it is the same LAPACK
    function, called with the same arguments. The difference is that ctypes releases the lock of the Python
    interpreter during the call, while SciPy does not, and its threads wait for each other. The function
    used by NumPy does release it, but rounds in another way: the nodes that have the same score would be
    removed in another order.

    Raises:
        numpy.linalg.LinAlgError: If the algorithm does not converge.
    """
    matrix = np.array(matrix, dtype=np.float64, order="F")  # A copy, because it is overwritten
    size = len(matrix)
    if matrix.shape != (size, size) or size == 0:
        raise ValueError(f"A square matrix is needed, not {matrix.shape}")

    eigenvalues = np.empty(size)
    num_found, status = ctypes.c_int(), ctypes.c_int()
    order, one = ctypes.c_int(size), ctypes.c_int(1)
    zero = ctypes.c_double(0)
    support = np.empty(2 * size, dtype=np.intc)
    eigenvectors = np.empty(1)  # Not computed

    def solve(work: np.ndarray, work_size: int, int_work: np.ndarray, int_work_size: int) -> None:
        _dsyevr(
            b"N", b"A", b"L", ctypes.byref(order), matrix.ctypes.data, ctypes.byref(order),
            # The interval of the eigenvalues, that is not used because all of them are computed
            ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(one), ctypes.byref(order),
            ctypes.byref(zero), ctypes.byref(num_found), eigenvalues.ctypes.data,
            eigenvectors.ctypes.data, ctypes.byref(one), support.ctypes.data,
            work.ctypes.data, ctypes.byref(ctypes.c_int(work_size)),
            int_work.ctypes.data, ctypes.byref(ctypes.c_int(int_work_size)), ctypes.byref(status),
        )
        if status.value != 0:
            raise LinAlgError(f"The eigenvalues were not found (LAPACK error {status.value})")

    # With -1, LAPACK returns the best size of the work arrays
    work, int_work = np.empty(1), np.empty(1, dtype=np.intc)
    solve(work, -1, int_work, -1)
    work, int_work = np.empty(int(work[0])), np.empty(int(int_work[0]), dtype=np.intc)
    solve(work, len(work), int_work, len(int_work))

    return eigenvalues
