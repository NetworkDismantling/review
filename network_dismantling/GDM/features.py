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

"""Features of the nodes. The models are trained on some of them, chosen by name."""
from typing import Callable, Dict, Sequence

import numpy as np
from graph_tool import Graph
from graph_tool.centrality import betweenness, eigenvector, pagerank
from graph_tool.clustering import local_clustering
from graph_tool.structure import kcore_decomposition


def _normalized(values: np.ndarray) -> np.ndarray:
    return values / values.max()


def _chi_squared(values: np.ndarray) -> np.ndarray:
    """Squared distance from the mean, divided by the mean."""
    mean = values.mean()

    return np.zeros(len(values)) if mean == 0 else (values - mean) ** 2 / mean


def _degree(network: Graph) -> np.ndarray:
    return _normalized(network.get_out_degrees(network.get_vertices()))


def _clustering_coefficient(network: Graph) -> np.ndarray:
    return np.array(local_clustering(network).a)


FEATURES: Dict[str, Callable[[Graph], np.ndarray]] = {
    "degree": _degree,
    "chi_degree": lambda network: _chi_squared(_degree(network)),
    "clustering_coefficient": _clustering_coefficient,
    "chi_lcc": lambda network: _chi_squared(_clustering_coefficient(network)),
    "kcore": lambda network: _normalized(kcore_decomposition(network).a),
    "eigenvectors": lambda network: eigenvector(network)[1].a,
    "pagerank_out": lambda network: pagerank(network).a,
    "betweenness_centrality": lambda network: betweenness(network)[0].a,
}


def compute_features(network: Graph, names: Sequence[str]) -> np.ndarray:
    """Return the features of all the vertices, one column for each name.

    Args:
        network: Network with at least one edge, and no filtered vertices.
        names: Keys of :data:`FEATURES`, in the order that the model expects.
    """
    return np.column_stack([FEATURES[name](network) for name in names])
