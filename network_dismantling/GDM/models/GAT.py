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

import torch
from torch.nn import functional as F

from network_dismantling.GDM.model_files import ModelConfig
from network_dismantling.GDM.models.layers.gat_conv import GATConv


class GAT_Model(torch.nn.Module):
    """Graph attention layers with a linear skip connection each, and fully connected layers.

    The result is a score between 0 and 1 for each node.

    Args:
        config: Architecture of the model.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()

        # The names of the attributes are those of the weights
        self.convolutional_layers = torch.nn.ModuleList()
        self.linear_layers = torch.nn.ModuleList()
        self.fullyconnected_layers = torch.nn.ModuleList()

        in_channels = len(config.features)
        for out_channels, heads in zip(config.conv_layers, config.heads, strict=True):
            self.convolutional_layers.append(
                GATConv(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    heads=heads,
                    concat=True,
                    negative_slope=0.2,
                    dropout=0.3,
                    bias=True,
                    add_self_loops=True,
                )
            )
            self.linear_layers.append(torch.nn.Linear(in_channels, out_channels * heads))
            in_channels = out_channels * heads

        for out_channels in (*config.fc_layers, 1):
            self.fullyconnected_layers.append(torch.nn.Linear(in_channels, out_channels))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for convolution, linear in zip(self.convolutional_layers, self.linear_layers):
            x = F.elu(convolution(x, edge_index) + linear(x))

        for linear in self.fullyconnected_layers:
            x = F.elu(linear(x))

        return torch.sigmoid(x.view(x.size(0)))
