#   This file is part of GDM (Graph Dismantling with Machine learning),
#   proposed in the paper "Machine learning dismantling and
#   early-warning signals of disintegration in complex systems"
#   by M. Grassia, M. De Domenico and G. Mangioni.
#
#   GDM is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   GDM is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with GDM.  If not, see <http://www.gnu.org/licenses/>.
from typing import Tuple

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.GDM.model_files import default_models, find_models
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.static_dismantlers import lcc_threshold_dismantler
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Parameter, Variant

# Shared with CoreGDM. Every model is run, and the result is the best one for each network
grid_info = dict(
    method_type="ml_based",
    dynamic=False,
    lcc_only=True,
    parameters={"model": Parameter(default_models(), choices=list(find_models()))},
    best_of="model",
    required_imports=["torch", "torch_geometric"],
)

# The reinsertion of the papers. Its target is the LCC size reached by the model
model_reinsertion = smallest_component.variant(ties="index", order="original", target="reached")


def model_predictor(network: Graph, sorting_function, **kwargs) -> Tuple[np.ndarray, float]:
    """Predictor for the methods that measure their time by themselves."""
    return sorting_function(network, **kwargs)


@dismantling_method(
    name="Graph Dismantling Machine",
    short_name="GDM",
    plot_color="#3080bd",
    source="https://github.com/NetworkScienceLab/GDM/",
    variants=[
        Variant(
            "GDMR",
            reinsertion=model_reinsertion,
            name="Graph Dismantling Machine + Reinsertion",
            plot_color="#084488",
        ),
    ],
    **grid_info,
)
@dismantler_wrapper(predictor=model_predictor, dismantler=lcc_threshold_dismantler)
def GDM(network: Graph, model: str, logger, **kwargs) -> Tuple[np.ndarray, float]:
    from network_dismantling.GDM.inference import predict

    return predict(network, model, logger=logger)
