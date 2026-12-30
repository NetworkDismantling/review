#   This file is part of CoreGDM (Core Graph Dismantling with Machine learning),
#   proposed in the paper " CoreGDM: Geometric Deep Learning Network Decycling
#   and Dismantling"  by M. Grassia and G. Mangioni.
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
#   along with CoreGDM.  If not, see <http://www.gnu.org/licenses/>.
from typing import Tuple

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.GDM.model_files import ModelConfig
from network_dismantling.GDM.python_interface import grid_info, model_predictor, model_reinsertion
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.static_dismantlers import two_core_threshold_dismantler


@dismantling_method(
    name="CoreGDM",
    short_name="CoreGDM",
    description=("The models of the Graph Dismantling Machine score the nodes of the 2-core. The trees that are left "
                 "are then broken."),
    source="https://github.com/NetworkScienceLab/CoreGDM/",
    # In the paper the reinsertion is part of the method
    reinsertion=model_reinsertion,
    **grid_info,
)
@dismantler_wrapper(predictor=model_predictor, dismantler=two_core_threshold_dismantler)
def CoreGDM(network: Graph, conv_layers: str, heads: str, fc_layers: str, features: str, seed: int,
            learning_rate: float, weight_decay: float, num_epochs: int, logger, **kwargs) -> Tuple[np.ndarray, float]:
    """The models of GDM score the nodes of the 2-core. The trees that are left are then broken."""
    from network_dismantling.GDM.inference import predict

    config = ModelConfig.from_parameters(
        conv_layers=conv_layers, heads=heads, fc_layers=fc_layers, features=features, seed=seed,
        learning_rate=learning_rate, weight_decay=weight_decay, num_epochs=num_epochs,
    )

    return predict(network, config, two_core_only=True, logger=logger)
