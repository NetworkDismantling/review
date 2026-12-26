#   This file is part of the Network Dismantling review,
#   proposed in the paper "Robustness and resilience of complex networks"
#   by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson,
#   Hernán A. Makse, Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.
#
#   This is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   The project is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with the code.  If not, see <http://www.gnu.org/licenses/>.
import importlib
import logging
import pkgutil
from pathlib import Path

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.registry import (
    DismantlingMethod,
    MethodVariant,
    ReinsertionMethod,
    dismantling_methods,
    named_variants,
    reinsertion_methods,
)

__all__ = [
    "DismantlingMethod",
    "MethodVariant",
    "ReinsertionMethod",
    "dismantler_wrapper",
    "dismantling_methods",
    "named_variants",
    "reinsertion_methods",
    "unavailable_modules",
]

logger = logging.getLogger(__name__)

# Methods are registered when the module that defines them is imported.
_DISCOVERY_NAMES = ("python_interface", "reinsertion_interface")

# Interfaces that could not be imported, with the reason, by module name.
unavailable_modules: dict[str, str] = {}


def _discover_methods() -> list[str]:
    """Import every ``python_interface`` and ``reinsertion_interface`` of the package.

    Only direct sub-packages are searched, so that nothing else is imported as a side effect.
    A missing third-party dependency just makes a method unavailable (e.g. torch outside the
    ``gdl`` environment). Any other failure is a bug in that method: it is logged with its
    traceback, and the other methods remain usable.

    Returns:
        The names of the imported modules.
    """
    # Not `__path__`: an editable installation adds the folder of the compiled modules to it
    package_folder = Path(__file__).resolve().parent

    imported = []
    for package in pkgutil.iter_modules([str(package_folder)]):
        if not package.ispkg or package.name.startswith("_"):
            continue

        for name in _DISCOVERY_NAMES:
            module_name = f"{__name__}.{package.name}.{name}"
            if not (package_folder / package.name / f"{name}.py").is_file():
                continue

            try:
                importlib.import_module(module_name)
            except ModuleNotFoundError as e:
                unavailable_modules[module_name] = str(e)
                if e.name is None or e.name.split(".")[0] == __name__:
                    logger.exception(f"{package.name} is broken: {e}")
                else:
                    logger.info(f"{package.name} is unavailable: it needs '{e.name}'")
            except Exception as e:
                unavailable_modules[module_name] = f"{type(e).__name__}: {e}"
                logger.exception(f"{package.name} is broken: {e}")
            else:
                imported.append(module_name)

    return imported


_discovered_modules = _discover_methods()
