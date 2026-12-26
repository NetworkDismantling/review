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
from network_dismantling.GDM.python_interface import grid_info, model_predictor, reinsertion_info
from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.static_dismantlers import two_core_threshold_dismantler


@dismantling_method(
    name="CoreGDM without reinsertion",
    short_name="CoreGDM -R",
    plot_color="#13334b",
    source="https://github.com/NetworkScienceLab/CoreGDM/",
    **grid_info,
)
@dismantler_wrapper(predictor=model_predictor, dismantler=two_core_threshold_dismantler)
def CoreGDM_no_reinsertion(network: Graph, model: str, logger, **kwargs) -> Tuple[np.ndarray, float]:
    """The models of GDM score the nodes of the 2-core. The trees that are left are then broken."""
    from network_dismantling.GDM.inference import predict

    return predict(network, model, two_core_only=True, logger=logger)


# In the paper the reinsertion is part of the method
CoreGDM = CoreGDM_no_reinsertion.add_variant(
    "CoreGDM",
    name="CoreGDM",
    short_name="CoreGDM",
    plot_color="#13334b",
    **reinsertion_info,
)
