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

import importlib
import pkgutil

from network_dismantling.GDM.models.GAT import GAT_Model
from network_dismantling.GDM.models.base import BaseModel

# Import every model module, so that its BaseModel subclasses are listed below. A module that
# cannot be imported is a bug and must not be hidden.
for module_info in pkgutil.iter_modules(__path__, prefix=f"{__name__}."):
    if not module_info.name.rsplit(".", 1)[-1].startswith("_"):
        importlib.import_module(module_info.name)

models_mapping = {cls.__name__: cls for cls in BaseModel.__subclasses__()}

__all__ = ["BaseModel", "GAT_Model", "models_mapping"]
