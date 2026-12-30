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
from dataclasses import fields
from typing import Dict, Tuple

import numpy as np
from graph_tool import Graph

from network_dismantling._sorters import dismantling_method
from network_dismantling.GDM.model_files import ModelConfig, default_models, find_models, models_folder
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.static_dismantlers import lcc_threshold_dismantler
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Parameter, Variant


def _model_parameters() -> Dict[str, Parameter]:
    """One parameter for each field of the models. The values are those of the default models."""
    default, available = [[config.parameters for config in configs] for configs in (default_models(), find_models())]
    if not available:
        raise FileNotFoundError(f"No models in {models_folder()}")

    return {
        # Without repetitions, in the same order
        name: Parameter(
            values=list(dict.fromkeys(parameters[name] for parameters in default)),
            choices=list(dict.fromkeys(parameters[name] for parameters in available)),
        )
        for name in available[0]
    }


# Shared with CoreGDM. Every model is run, and the result is the best one for each network
grid_info = dict(
    method_type="ml_based",
    dynamic=False,
    lcc_only=True,
    parameters=_model_parameters(),
    best_of=[field.name for field in fields(ModelConfig)],
    # In the order of the published grid. The others are only run if they are selected
    combinations=[config.parameters for config in dict.fromkeys([*default_models(), *find_models()])],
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
    description=("A graph neural network gives a score to the nodes, once. It was trained on small networks, whose "
                 "optimal dismantling is known."),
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
def GDM(network: Graph, conv_layers: str, heads: str, fc_layers: str, features: str, seed: int, learning_rate: float,
        weight_decay: float, num_epochs: int, logger, **kwargs) -> Tuple[np.ndarray, float]:
    """Score the nodes with a model. The parameters are the fields of ``ModelConfig``, in _model_files.py_."""
    from network_dismantling.GDM.inference import predict

    config = ModelConfig.from_parameters(
        conv_layers=conv_layers, heads=heads, fc_layers=fc_layers, features=features, seed=seed,
        learning_rate=learning_rate, weight_decay=weight_decay, num_epochs=num_epochs,
    )

    return predict(network, config, logger=logger)
