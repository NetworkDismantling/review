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

"""Train the models on small networks, whose best attacks are known. See `dataset_generator.py`."""
import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from graph_tool import Graph
from torch_geometric import seed_everything
from tqdm.auto import tqdm

from network_dismantling.common.dataset_providers import init_network_provider
from network_dismantling.common.logging import TqdmLoggingHandler
from network_dismantling.GDM.features import compute_features
from network_dismantling.GDM.inference import default_device, make_edge_index
from network_dismantling.GDM.model_files import ModelConfig, published_grid
from network_dismantling.GDM.models import GAT_Model


@dataclass(frozen=True)
class TrainingNetwork:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor


def _read_target(network: Graph, name: str) -> np.ndarray:
    values = network.vertex_properties[name]
    if values.value_type() == "string":
        # In some of the published networks, where the empty values are zeros
        return np.array([float(values[vertex] or 0) for vertex in network.vertices()])

    return np.array(values.a, dtype=float)


def load_training_networks(location: Path, features: Sequence[str], target: str) -> List[TrainingNetwork]:
    """Load all the networks of a directory, sorted by file name.

    Raises:
        ValueError: If there are no networks, or one has no property with the name of the target.
    """
    networks = []
    for name, network in init_network_provider(location):
        if target not in network.vertex_properties:
            raise ValueError(f"The network {name} has no vertex property '{target}'")
        networks.append(TrainingNetwork(
            x=torch.from_numpy(compute_features(network, features)).to(torch.float),
            edge_index=make_edge_index(network),
            y=torch.from_numpy(_read_target(network, target)).to(torch.float),
        ))
    if not networks:
        raise ValueError(f"No networks in {location}")

    return networks


def train_model(
        config: ModelConfig,
        networks: Sequence[TrainingNetwork],
        device: str = "cpu",
        logger: logging.Logger = logging.getLogger("dummy"),
) -> GAT_Model:
    """Train a model, with one step of the optimizer for each network and epoch.

    Args:
        config: Architecture of the model and parameters of the training.
        networks: The networks, in the order in which they are used.
        device: Where to train.
        logger: Logger instance.
    """
    seed_everything(config.seed)
    model = GAT_Model(config).to(device)
    # The dropout does not depend on how many weights were initialized
    seed_everything(config.seed)

    networks = [
        TrainingNetwork(network.x.to(device), network.edge_index.to(device), network.y.to(device))
        for network in networks
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    model.train()
    for epoch in range(1, config.num_epochs + 1):
        losses = []
        for network in networks:
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(network.x, network.edge_index), network.y)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        logger.debug(f"Epoch {epoch}, loss {torch.stack(losses).mean().item():.5f}")

    return model.eval()


def save_weights(model: GAT_Model, path: Path) -> None:
    """Save the weights. An interruption does not leave an incomplete file, that would be taken as a trained model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary_path)
    temporary_path.replace(path)


def main(args: argparse.Namespace, logger: logging.Logger = logging.getLogger("dummy")) -> None:
    configs = [
        ModelConfig.from_architecture(
            text, seed=args.seed, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
            num_epochs=args.num_epochs,
        )
        for text in args.models
    ]
    networks = load_training_networks(args.location, configs[0].features, args.target)
    device = default_device()
    # The networks are too small to share the work: more threads only make the training slower
    torch.set_num_threads(1)
    logger.info(f"Training {len(configs)} models on {len(networks)} networks, on {device}")

    for config in tqdm(configs, desc="Models"):
        path = args.output / f"{config.file_stem}.h5"
        if path.exists():
            logger.info(f"{config.name} was already trained. Skipping.")
            continue
        save_weights(train_model(config, networks, device, logger), path)
        logger.info(f"Saved {path}")


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s :: %(levelname)-8s :: %(message)s", level=logging.INFO,
                        handlers=[TqdmLoggingHandler()])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-l", "--location", type=Path, required=True, help="Directory of the training networks")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Directory of the weights. The models that it already contains are not trained again")
    parser.add_argument("-m", "--models", nargs="+", default=published_grid(), metavar="ARCHITECTURE",
                        help="Architectures to train: sizes of the convolutional layers, heads and sizes of the "
                             "fully connected layers, e.g. CL40_30_H5_5_FL100_100 (default: the 612 of the papers)")
    parser.add_argument("--target", default="t_0.18", help="Vertex property to learn (default: %(default)s)")
    parser.add_argument("--num_epochs", type=int, default=ModelConfig.num_epochs, help="(default: %(default)s)")
    parser.add_argument("--learning_rate", type=float, default=ModelConfig.learning_rate, help="(default: %(default)s)")
    parser.add_argument("--weight_decay", type=float, default=ModelConfig.weight_decay, help="(default: %(default)s)")
    parser.add_argument("--seed", type=int, default=ModelConfig.seed, help="(default: %(default)s)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show the loss of each epoch")

    args = parser.parse_args()
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    main(args, logger=logger)
