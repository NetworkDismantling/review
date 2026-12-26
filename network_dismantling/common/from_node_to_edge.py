#   This file is part of the Network Dismantling review,
#   proposed in the paper "Robustness and resilience of complex networks"
#   by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson,
#   Hernán A. Makse, Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.
#
#   This is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   The project is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with the code.  If not, see <http://www.gnu.org/licenses/>.

import logging
from datetime import timedelta
from functools import wraps
from time import time
from typing import Callable

import numpy as np
from graph_tool import Graph


def from_node_to_edge_heuristic(function: Callable, operator=np.add, ) -> Callable:
    @wraps(function)
    def wrapper(network: Graph, sorting_function: Callable, logger=logging.getLogger('dummy'), **kwargs):
        total_time = 0

        while True:
            logger.debug(f"Computing the new predictions...")
            start_time = time()

            node_values: np.ndarray = sorting_function(network, **kwargs)
            time_spent = time() - start_time
            logger.debug("Heuristics returned. Took {}".format(timedelta(seconds=(time_spent))))

            adjacent_nodes: np.ndarray = network.get_edges()
            edge_values = operator(node_values.take(adjacent_nodes[:, 0]), node_values.take(adjacent_nodes[:, 1]))
            logger.debug("Computing edge values")

            total_time += time_spent

            yield edge_values, total_time

    function_name = function.__name__

    if function_name.startswith("get_"):
        function_name = function_name.removeprefix("get_")
        new_function_name = "get_"
    else:
        new_function_name = ""

    new_function_name += f"edge_o{operator.__name__}_{function_name}"
    wrapper.__name__ = new_function_name

    return wrapper
