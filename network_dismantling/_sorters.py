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
"""Decorators that create and register the methods. The functions become instances of the classes in
:mod:`network_dismantling.registry`."""
from typing import Callable

from network_dismantling.registry import (
    DismantlingMethod,
    ReinsertionMethod,
    register_dismantling_method,
    register_reinsertion_method,
)


def dismantling_method(short_name: str, **kwargs) -> Callable[[Callable], DismantlingMethod]:
    """Register a function as a dismantling method.

    Args:
        short_name: Name for the plots and the tables.
        **kwargs: Other arguments of :class:`~network_dismantling.registry.DismantlingMethod`, e.g.
            ``name``, ``parameters``, ``reinsertion`` and ``variants``.
    """

    def decorator(function: Callable) -> DismantlingMethod:
        method = DismantlingMethod(function, short_name, **kwargs)
        register_dismantling_method(method)

        return method

    return decorator


def reinsertion_method(short_name: str, **kwargs) -> Callable[[Callable], ReinsertionMethod]:
    """Register a function as a reinsertion method.

    It chooses which of the removed nodes to put back, and can be combined with every dismantling
    method. Reinsertion methods are found in the modules named ``*.reinsertion_interface``.

    Args:
        short_name: Name for the plots and the tables.
        **kwargs: Other arguments of :class:`~network_dismantling.registry.ReinsertionMethod`, e.g.
            ``name`` and ``parameters``.
    """

    def decorator(function: Callable) -> ReinsertionMethod:
        method = ReinsertionMethod(function, short_name, **kwargs)
        register_reinsertion_method(method)

        return method

    return decorator
