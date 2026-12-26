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

"""Predictions of the trained models. This module needs PyTorch."""
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from graph_tool import Graph, GraphView
from graph_tool.structure import kcore_decomposition

from network_dismantling.GDM.features import compute_features
from network_dismantling.GDM.model_files import ModelConfig, find_models
from network_dismantling.GDM.models import GAT_Model


@dataclass(frozen=True)
class ModelInput:
    """What the models need to know about a network."""

    vertices: np.ndarray  # The vertices to score
    x: torch.Tensor
    edge_index: torch.Tensor
    preparation_time: float


# The candidates of the grid run one after the other on the same network, and the features take
# longer to compute than most of the models: keep the last ones
_last_input: Optional[Tuple[tuple, ModelInput]] = None


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path: Path, device: str = "cpu") -> GAT_Model:
    """Build the model described by the name of the file, and load its weights.

    Raises:
        RuntimeError: If the weights are not those of the model.
    """
    model = GAT_Model(ModelConfig.from_file_stem(path.stem))
    weights = torch.load(path, map_location=device, weights_only=True)

    # Each layer uses the same matrix for both endpoints, that has two names. Only one is stored
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [name for name in missing if not name.endswith(".lin_r.weight")]
    if missing or unexpected:
        raise RuntimeError(f"Wrong weights in {path}. Missing: {missing}, unexpected: {unexpected}")

    return model.to(device).eval()


def make_edge_index(network: Graph) -> torch.Tensor:
    """Return both the directions of every edge, one after the other."""
    edges = network.get_edges().astype(np.int64)

    return torch.from_numpy(np.stack([edges, edges[:, ::-1]], axis=1).reshape(-1, 2).T.copy())


def prepare_input(network: Graph, features: Sequence[str], two_core_only: bool, device: str) -> ModelInput:
    """Compute the features and the edges.

    Args:
        network: The network. If it has a graph property ``network_hash``, the result is kept until
            the next call, in case it is the same.
        features: Names of the features.
        two_core_only: Whether the models only see the 2-core, as if it was the whole network.
        device: Where to put the tensors.
    """
    global _last_input

    key = None
    if "network_hash" in network.graph_properties:
        key = (network.graph_properties["network_hash"], tuple(features), two_core_only, device)
        if _last_input is not None and _last_input[0] == key:
            return _last_input[1]
    _last_input = None  # Free the memory before using more

    start_time = perf_counter()
    vertices = network.get_vertices()
    if two_core_only:
        is_in_core = kcore_decomposition(network).a > 1
        vertices = np.flatnonzero(is_in_core)
        # The vertices left keep their order
        network = Graph(GraphView(network, vfilt=is_in_core), prune=True)

    x = np.empty((0, len(features)))
    if network.num_edges() > 0:
        x = compute_features(network, features)
    model_input = ModelInput(
        vertices=vertices,
        x=torch.from_numpy(x).to(device, torch.float),
        edge_index=make_edge_index(network).to(device),
        preparation_time=perf_counter() - start_time,
    )
    if key is not None:
        _last_input = (key, model_input)

    return model_input


@torch.inference_mode()
def predict(
        network: Graph,
        model: str,
        two_core_only: bool = False,
        logger: logging.Logger = logging.getLogger("dummy"),
) -> Tuple[np.ndarray, float]:
    """Score the vertices of a network.

    Args:
        network: The network.
        model: Name of the model. See :mod:`network_dismantling.GDM.model_files`.
        two_core_only: Whether to consider only the 2-core.
        logger: Logger instance.

    Returns:
        The score of each vertex, 0 for those that are not considered, and the seconds spent. They
        include the time to compute the features, even if they were already known, and not the time
        to load the model.
    """
    path = find_models()[model]
    device = default_device()
    features = ModelConfig.from_file_stem(path.stem).features
    scores = np.zeros(network.num_vertices(), dtype=np.float32)

    model_input = prepare_input(network, features, two_core_only, device)
    if len(model_input.x) == 0:
        return scores, model_input.preparation_time

    module = load_model(path, device)
    start_time = perf_counter()
    scores[model_input.vertices] = module(model_input.x, model_input.edge_index).cpu().numpy()
    elapsed = model_input.preparation_time + perf_counter() - start_time
    logger.debug(f"{model} scored {len(model_input.vertices)} nodes in {elapsed:.2f} s, on {device}")

    return scores, elapsed
