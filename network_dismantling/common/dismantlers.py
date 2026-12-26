"""Dismantlers for the methods that choose a node at a time.

The scores may change after each removal, and the methods may need to know if a node was removed:
the generator gets the network without the edges of the removed nodes. When all the nodes are
scored in advance, :mod:`network_dismantling.common.static_dismantlers` is much faster.
"""
import logging
from datetime import timedelta
from functools import wraps
from time import time
from typing import Callable, Dict, Tuple

import numpy as np
from graph_tool import Graph
from scipy.integrate import simpson

from network_dismantling.common.core import Components, to_core_graph
from network_dismantling.common.evaluation import evaluate_removals
from network_dismantling.common.removal import Removal, RemovalsList
from network_dismantling.common.static_dismantlers import (
    threshold_dismantler as static_threshold_dismantler,
)


def get_predictions(
        network: Graph,
        sorting_function: Callable,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs,
) -> tuple[np.ndarray, float]:
    logger.debug("Calling the sorting function...")
    start_time = time()

    values = sorting_function(network, **kwargs)

    time_spent = time() - start_time
    logger.debug(f"Heuristics returned. Took {timedelta(seconds=time_spent)}")

    return values, time_spent


class _NodeRemover:
    """Remove nodes from a network, and record the size of the components after each removal."""

    def __init__(self, network: Graph):
        self.removals: RemovalsList = []
        self.components = Components(to_core_graph(network))
        self.slcc_peak = self.components.slcc_size

        self._network = network
        self._network.set_fast_edge_removal(fast=True)
        self._vertex_index: Dict[int, int] = {
            static_id: index
            for index, static_id in enumerate(network.vertex_properties["static_id"].a.tolist())
        }

    def in_lcc(self, static_id: int) -> bool:
        return self.components.in_lcc(self._vertex_index[static_id])

    def remove(self, static_id: int, prediction: float) -> None:
        index = self._vertex_index[static_id]
        self.components.remove(index)
        self.slcc_peak = max(self.slcc_peak, self.components.slcc_size)
        # Removing only the edges is faster than removing the vertex, and keeps the indices
        self._network.clear_vertex(self._network.vertex(index))

        self.removals.append(
            Removal(
                removal_num=len(self.removals) + 1,
                node_id=static_id,
                prediction=float(prediction),
                lcc_size=self.components.lcc_size,
                slcc_size=self.components.slcc_size,
            )
        )


def threshold_dismantler(
        network: Graph,
        node_generator: Callable,
        generator_args: Dict,
        stop_condition: int,
        early_stopping_auc=np.inf,
        early_stopping_removals=np.inf,
        logger=logging.getLogger("dummy"),
) -> Tuple[RemovalsList, None, None]:
    """Remove the nodes in the order they are generated, wherever they are.

    Args:
        network: The network. The edges of the removed nodes are deleted.
        node_generator: Called with the network and ``generator_args``. Yields the static ID and
            the score of the next node to remove.
        generator_args: Arguments of the generator.
        stop_condition: Stop when the LCC is not larger than this number of nodes.
        early_stopping_auc: Give up when both this area under the curve and
            ``early_stopping_removals`` are exceeded. The last removal has then number -1.
        early_stopping_removals: See ``early_stopping_auc``.
        logger: Logger instance.

    Returns:
        The removals, and two placeholders for the prediction and the dismantling time. Removed
        nodes do not count as components.
    """
    generator_args.setdefault("logger", logger)

    remover = _NodeRemover(network)
    removals = remover.removals
    for static_id, prediction in node_generator(network, **generator_args):
        remover.remove(static_id, prediction)

        if remover.components.lcc_size <= stop_condition:
            break

        if (
                len(removals) > early_stopping_removals
                and simpson([r.lcc_size for r in removals], dx=1) > early_stopping_auc
        ):
            removals.append(Removal(-1, -1, -1.0, -1, -1))

            logger.debug("EARLY STOPPING")
            break

    return removals, None, None


def lcc_threshold_dismantler(
        network: Graph,
        node_generator: Callable,
        generator_args: Dict,
        stop_condition: int,
        logger=logging.getLogger("dummy"),
        **kwargs
) -> Tuple[RemovalsList, None, None]:
    """Remove the nodes in the order they are generated, skipping those outside the LCC.

    The generator is told, as the value of ``yield``, if the node was removed. If several
    components are the largest, their nodes are all accepted.

    See :func:`threshold_dismantler` for the arguments and the returned values.
    """
    removals = _remove_from_lcc(
        network,
        node_generator,
        generator_args,
        is_dismantled=lambda remover: remover.components.lcc_size <= stop_condition,
    )

    return removals, None, None


def lcc_peak_dismantler(
        network: Graph,
        node_generator: Callable,
        generator_args: Dict,
        stop_condition: int,
        logger: logging.Logger = logging.getLogger("dummy"),
        **kwargs
) -> Tuple[RemovalsList, None, None]:
    """Like :func:`lcc_threshold_dismantler`, but also stop at the percolation transition.

    That is, when the LCC is not larger than the largest SLCC seen so far.
    """
    removals = _remove_from_lcc(
        network,
        node_generator,
        generator_args,
        is_dismantled=lambda remover: (
                remover.components.lcc_size <= max(remover.slcc_peak, stop_condition)
        ),
    )

    return removals, None, None


def _remove_from_lcc(
        network: Graph,
        node_generator: Callable,
        generator_args: Dict,
        is_dismantled: Callable[[_NodeRemover], bool],
) -> RemovalsList:
    remover = _NodeRemover(network)
    generator = node_generator(network, **generator_args)

    was_removed = None
    while True:
        try:
            static_id, prediction = generator.send(was_removed)
        except StopIteration:
            # No more nodes to remove
            break

        was_removed = remover.in_lcc(static_id)
        if was_removed:
            remover.remove(static_id, prediction)

            if is_dismantled(remover):
                generator.close()
                break

    return remover.removals


def enqueued(original_function=None,
             *,
             kwarg_name: str = "jobs_semaphore",
             ):
    """
    https://stackoverflow.com/questions/3888158/making-decorators-with-optional-arguments
    """

    def _decorate(function):
        @wraps(function)
        def wrapped_function(*args, **kwargs):
            # logger = kwargs.get("logger")
            # process_queue: Queue = kwargs.pop("process_queue")
            semaphore = kwargs.pop(kwarg_name)
            with semaphore:
                try:
                    return function(*args, **kwargs)

                except Exception as e:
                    raise e
                finally:
                    pass

        return wrapped_function

    if original_function:
        return _decorate(original_function)

    return _decorate


def dismantler_wrapper(
        original_function=None,
        dynamic: bool = False,
        predictor: Callable = get_predictions,
        dismantler: Callable = static_threshold_dismantler,
):
    """
    https://stackoverflow.com/questions/3888158/making-decorators-with-optional-arguments
    """

    if dynamic:
        # This will be SLOW. We use the python dismantler...
        # Register the dynamic method using a function instead of the decorator
        pass

    def _decorate(function):
        @wraps(function)
        def wrapper(
                network: Graph,
                predictor: Callable = predictor,
                dismantler: Callable = dismantler,
                **kwargs
        ):
            generator_args = kwargs.pop("generator_args", {})

            logger: logging.Logger

            try:
                logger = kwargs.get("logger")

                generator_args.setdefault("logger", logger)
            except KeyError:
                logger = generator_args.get("logger",
                                            logging.getLogger("dummy")
                                            )
            logger.debug(f"Passing kwargs to dismantler: {kwargs}")

            generator_args["sorting_function"] = function

            # kwargs["generator_args"] = generator_args
            removals, prediction_time, dismantle_time = dismantler(
                network=network,
                predictor=predictor,
                generator_args=generator_args,
                # stop_condition=stop_condition,
                # *args,
                **kwargs,
                # **generator_args,
            )

            return {
                "removals": np.array(removals, dtype=object),
                **evaluate_removals(removals),
                "prediction_time": prediction_time,
                "dismantle_time": dismantle_time,
            }

        return wrapper

    if original_function:
        return _decorate(original_function)

    return _decorate
