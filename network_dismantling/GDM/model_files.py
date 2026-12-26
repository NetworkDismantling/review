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

"""The trained models of GDM, found by the name of their files. PyTorch is not needed here."""
import os
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

from network_dismantling.GDM.features import FEATURES

# Folder with the weights to use instead of the published ones
MODELS_FOLDER_VARIABLE = "GDM_MODELS_FOLDER"
PUBLISHED_MODELS_FOLDER = (
    Path(__file__).resolve().parent / "out" / "models_newpg" / "synth_train_NEW" / "t_0.18" / "GAT_Model"
)

# Architectures tried in the papers. Those whose layers and heads are not as many are skipped
CONV_LAYERS = (
    (5,), (10,), (20,), (50,), (5, 5), (10, 10), (20, 20), (50, 50), (100, 100), (5, 5, 5), (10, 10, 10),
    (20, 20, 20), (20, 10, 5), (30, 20), (30, 20, 10), (40, 30), (5, 5, 5, 5), (10, 10, 10, 10), (20, 20, 20, 20),
    (40, 30, 20, 10),
)
FC_LAYERS = ((100,), (40, 40, 40), (50, 30, 30), (100, 100), (40, 30, 20), (50, 30, 30, 30))
HEADS = (
    (1,), (5,), (10,), (15,), (20,), (30,), (1, 1), (5, 5), (10, 10), (15, 15), (20, 20), (30, 30), (1, 1, 1),
    (10, 10, 10), (20, 20, 20), (30, 30, 30), (1, 1, 1, 1), (5, 5, 5, 5), (10, 10, 10, 10), (20, 20, 20, 20),
)


def _layers(prefix: str) -> str:
    return rf"_{prefix}(?P<{prefix}>\d+(?:_\d+)*)"


_ARCHITECTURE = _layers("CL") + _layers("H") + _layers("FL")
# What is written as a constant was never changed: see the arguments of GAT_Model
_FILE_NAME_PATTERN = re.compile(
    r"F(?P<features>[a-z_]+)" + _ARCHITECTURE +
    r"_1_CTrue(?:_True)*_NS0\.2(?:_0\.2)*_D0\.3(?:_0\.3)*_BTrue(?:_True)*"
    r"_S(?P<seed>\d+)_L(?P<learning_rate>[\de.\-]+)_WD(?P<weight_decay>[\de.\-]+)_E(?P<num_epochs>\d+)_SNone"
)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture of a model, and how it was trained. The default values are the published ones."""

    conv_layers: Tuple[int, ...]
    heads: Tuple[int, ...]
    fc_layers: Tuple[int, ...]  # Without the last one, which always has size 1

    features: Tuple[str, ...] = ("chi_degree", "clustering_coefficient", "degree", "kcore")
    seed: int = 0
    learning_rate: float = 0.003
    weight_decay: float = 1e-5
    num_epochs: int = 50

    def __post_init__(self):
        if len(self.conv_layers) != len(self.heads):
            raise ValueError(f"{len(self.conv_layers)} convolutional layers, but heads for {len(self.heads)}")

    @property
    def architecture(self) -> str:
        """E.g. ``CL100_100_H10_10_FL50_30_30_30``."""
        return f"CL{_join(self.conv_layers)}_H{_join(self.heads)}_FL{_join(self.fc_layers)}"

    @property
    def file_stem(self) -> str:
        def repeated(value) -> str:
            return _join([value] * len(self.conv_layers))

        return (
            f"F{_join(self.features)}_{self.architecture}_1_C{repeated(True)}_NS{repeated(0.2)}_D{repeated(0.3)}"
            f"_B{repeated(True)}_S{self.seed}_L{self.learning_rate}_WD{self.weight_decay}_E{self.num_epochs}_SNone"
        )

    @property
    def name(self) -> str:
        """Value of the parameter ``model``: the architecture, or the whole name if the rest is not as published."""
        is_as_published = self == ModelConfig(self.conv_layers, self.heads, self.fc_layers)

        return self.architecture if is_as_published else self.file_stem

    @classmethod
    def from_architecture(cls, text: str, **training) -> "ModelConfig":
        """Inverse of :attr:`architecture`.

        Args:
            text: The architecture.
            **training: Other fields, if they are not the published ones.

        Raises:
            ValueError: If it is not an architecture.
        """
        match = re.fullmatch(_ARCHITECTURE, f"_{text}")
        if match is None:
            raise ValueError(f"{text} is not like CL40_30_H5_5_FL100_100")

        return cls(*_layer_sizes(match), **training)

    @classmethod
    def from_file_stem(cls, stem: str) -> "ModelConfig":
        """Raises:
            ValueError: If it is not the name of a model.
        """
        match = _FILE_NAME_PATTERN.fullmatch(stem)
        if match is None:
            raise ValueError(f"{stem} is not the name of a GDM model")

        return cls(
            *_layer_sizes(match),
            features=_split_features(match["features"]),
            seed=int(match["seed"]),
            learning_rate=float(match["learning_rate"]),
            weight_decay=float(match["weight_decay"]),
            num_epochs=int(match["num_epochs"]),
        )


def _layer_sizes(match: re.Match) -> List[Tuple[int, ...]]:
    return [tuple(int(size) for size in match[prefix].split("_")) for prefix in ("CL", "H", "FL")]


def _join(values) -> str:
    return "_".join(str(value) for value in values)


def _split_features(text: str) -> Tuple[str, ...]:
    """Split names that contain the separator themselves."""
    known = "|".join(sorted(FEATURES, key=len, reverse=True))
    if not re.fullmatch(rf"(?:{known})(?:_(?:{known}))*", text):
        raise ValueError(f"Some of the features {text} are unknown")

    return tuple(re.findall(rf"(?:^|_)({known})(?=_|$)", text))


def published_grid() -> List[str]:
    """Names of the 612 models tried in the papers."""
    return [
        ModelConfig(conv_layers, heads, fc_layers).name
        for conv_layers, fc_layers, heads in product(CONV_LAYERS, FC_LAYERS, HEADS)
        if len(conv_layers) == len(heads)
    ]


def models_folder() -> Path:
    return Path(os.environ.get(MODELS_FOLDER_VARIABLE) or PUBLISHED_MODELS_FOLDER)


def find_models() -> Dict[str, Path]:
    """Return the available weights, by name of the model. Those of unknown models are ignored."""
    models = {}
    for path in sorted(models_folder().glob("*.h5")):
        try:
            models[ModelConfig.from_file_stem(path.stem).name] = path
        except ValueError:
            continue

    return models


def default_models() -> List[str]:
    """Return the models of the published grid whose weights are available, or all if there are none."""
    available = find_models()

    return [name for name in published_grid() if name in available] or list(available)
