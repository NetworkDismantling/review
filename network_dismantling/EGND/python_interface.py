import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.common.core import to_core_graph
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import removal_scores
from network_dismantling.GND._native import ensemble_gnd_run, ensemble_seeds
from network_dismantling.GND.python_interface import AUTHORS_SEED
from network_dismantling.registry import Parameter


@dismantling_method(
    name="Ensemble Generalized Network Dismantling",
    short_name="EGND",
    description=("Run Generalized Network Dismantling from many random initial vectors, and keep the shortest "
                 "sequence of removals."),
    source="https://github.com/renxiaolong/2019-Ensemble-approach-for-generalized-network-dismantling",
    parameters={
        "runs": Parameter([1000], minimum=1),
        "seed": Parameter([AUTHORS_SEED], minimum=0, maximum=2 ** 32 - 1),
    },
)
@dismantler_wrapper
def EGND(network: Graph,
         runs: int,
         seed: int,
         stop_condition: int,
         num_threads: int = 1,
         logger: logging.Logger = logging.getLogger("dummy"),
         **kwargs) -> np.ndarray:
    """Ensemble GND, with unit costs: run GND from many initial vectors, and keep the shortest removal.

    The algorithm is in ``GND/native/gnd.cpp``. Every run gives the same removals as in the original code, in
    ``original/``.

    Args:
        network: The network.
        runs: Number of runs.
        seed: Seed of the generator that draws the seed of each run.
        stop_condition: Target size of the LCC.
        num_threads: How many runs are made together. The result does not depend on it.
        logger: Logger instance.

    Returns:
        The scores of the vertices: the highest is removed first, 0 is not removed.

    Raises:
        RuntimeError: If the largest component cannot be split.
    """
    graph = to_core_graph(network)

    shortest = None
    with ThreadPoolExecutor(num_threads) as executor:
        # In the order of the seeds: the first of the shortest is kept, as in the original code
        seeds = ensemble_seeds(runs, seed)
        for removed in executor.map(lambda run_seed: ensemble_gnd_run(graph, stop_condition, run_seed), seeds):
            if shortest is None or len(removed) < len(shortest):
                shortest = removed
    logger.debug(f"The shortest removal of {runs} runs has {len(shortest)} nodes")

    return removal_scores(network, shortest, reinserted=[], order="original")
