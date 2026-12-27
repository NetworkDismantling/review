"""The code of the authors of Min-Sum, to compare it with the one in ``native/``.

It is not used to dismantle the networks: see :mod:`network_dismantling.utils.compare_originals`.

The code is by Alfredo Braunstein, with some changes. ``decycler.cpp`` receives the seed of the order in which
the nodes are updated, and always uses the random numbers of Linux: they depended on the system. ``treebreaker.py``
runs on Python 3, on trees of any depth.
"""
import logging
import sys
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from graph_tool import Graph
from graph_tool.generation import remove_parallel_edges, remove_self_loops

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.logging.pipe import LogPipe
from network_dismantling.common.reinsertion import removal_scores

_FOLDER = Path(__file__).resolve().parent


def _read_nodes(text: str) -> np.ndarray:
    """Read the lines ``S <node> ...``, and skip the messages. For the programs, the nodes start from 1."""
    lines = (line.split() for line in text.splitlines())

    return np.array([int(line[1]) for line in lines if line and line[0] == "S"], dtype=np.int64) - 1


def _run_programs(
        network: Graph,
        stop_condition: int,
        seed: int,
        with_reinsertion: bool,
        timeout: float | None,
        logger: logging.Logger,
) -> np.ndarray:
    # The tree breaker would find a cycle in two parallel edges
    remove_parallel_edges(network)
    remove_self_loops(network)
    if network.num_edges() == 0:
        return np.zeros(network.num_vertices(), dtype=np.int64)

    edges = "".join(f"E {source} {target}\n" for source, target in network.get_edges() + 1)

    with (
        TemporaryDirectory() as folder,
        LogPipe(logger=logger, level=logging.DEBUG) as output,
    ):
        def run_program(*command, text: str) -> str:
            # Not a pipe between the programs, that would hide the failure of the first
            input_file = Path(folder, "input")
            input_file.write_text(text)
            with input_file.open() as file:
                return run([*map(str, command)], stdin=file, capture_output=True, text=True, check=True,
                           timeout=timeout).stdout

        run(["make", f"PREFIX={sys.prefix}"], cwd=_FOLDER, stdout=output, stderr=output, check=True)
        decycling = run_program(_FOLDER / "decycler", "--output", "--order-seed", seed, text=edges)
        breaking = run_program(sys.executable, _FOLDER / "treebreaker.py", stop_condition, text=edges + decycling)
        nodes = decycling + breaking
        if with_reinsertion:
            nodes = run_program(_FOLDER / "reverse-greedy", "--threshold", stop_condition, text=edges + nodes)

    return removal_scores(network, _read_nodes(nodes), reinserted=[], order="original")


@dismantler_wrapper
def min_sum(network: Graph,
            stop_condition: int,
            seed: int,
            timeout: float | None = None,
            logger: logging.Logger = logging.getLogger("dummy"),
            **kwargs) -> np.ndarray:
    """Compile and run the programs. The arguments are those of the method, plus ``timeout`` in seconds.

    The time limit is for each program.

    Raises:
        subprocess.CalledProcessError: If the compilation or a program fail.
        subprocess.TimeoutExpired: If a program takes too long.
    """
    return _run_programs(network, stop_condition, seed, with_reinsertion=False, timeout=timeout, logger=logger)


@dismantler_wrapper
def min_sum_with_reinsertion(network: Graph,
                             stop_condition: int,
                             seed: int,
                             timeout: float | None = None,
                             logger: logging.Logger = logging.getLogger("dummy"),
                             **kwargs) -> np.ndarray:
    """Same as :func:`min_sum`, followed by the reinsertion of the authors."""
    return _run_programs(network, stop_condition, seed, with_reinsertion=True, timeout=timeout, logger=logger)


ORIGINALS = {"MS": min_sum, "MSR": min_sum_with_reinsertion}
