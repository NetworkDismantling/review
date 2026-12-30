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
"""List the methods and their parameters, or describe some of them.

Every method can be followed by a reinsertion, e.g. GND+smallest_component. If no value of a parameter is
chosen, all the default ones are run.
"""
import math
import textwrap
from typing import Iterable, List, Optional, Sequence

from network_dismantling import dismantling_methods, named_variants, reinsertion_methods, unavailable_modules
from network_dismantling.common.cli_arguments import make_parser, missing_packages
from network_dismantling.registry import DismantlingMethod, Parameter, ReinsertionMethod

_MAX_VALUES = 8
_INDENT = "    "


def join_values(values: Iterable) -> str:
    """Return the first values, and how many they are if there are others."""
    texts = [str(value).lower() if isinstance(value, bool) else str(value) for value in values]
    if len(texts) > _MAX_VALUES:
        texts = [*texts[:_MAX_VALUES], f"... ({len(texts)} values)"]

    return ", ".join(texts)


def _limit(value: int | float, inside: str, excluded: str) -> str:
    """Describe a limit. The closest number to an integer means that the integer itself is not accepted."""
    if isinstance(value, float) and value != round(value) and math.isclose(value, round(value), abs_tol=1e-15):
        return f"{excluded} {round(value)}"

    return f"{inside} {value}"


def accepted_values(parameter: Parameter) -> List[str]:
    """Describe the limits of the values of a parameter, those that it has."""
    accepted = []
    if parameter.choices is not None and parameter.choices != parameter.values:
        accepted.append(f"one of: {join_values(parameter.choices)}")
    if parameter.minimum is not None:
        accepted.append(_limit(parameter.minimum, "from", "over"))
    if parameter.maximum is not None:
        accepted.append(_limit(parameter.maximum, "to", "under"))

    return accepted


def describe_parameter(name: str, parameter: Parameter) -> str:
    """Return the default values of a parameter, its type and the accepted values."""
    details = " ".join([parameter.type.__name__, *accepted_values(parameter)])

    return f"{name} = {join_values(parameter.values)}  ({details})"


def _summary(method: DismantlingMethod | ReinsertionMethod) -> List[str]:
    lines = [f"{method.key}  -  {method.name}"]
    lines += [_INDENT + describe_parameter(name, parameter) for name, parameter in method.parameters.items()]
    if isinstance(method, DismantlingMethod):
        if method.best_of:
            lines.append(f"{_INDENT}the result is the best run of: {', '.join(method.best_of)}")
        if method.reinsertion is not None:
            lines.append(f"{_INDENT}followed by {method.reinsertion.key}, unless '+none' is added")
        if method.variants:
            lines.append(f"{_INDENT}names: {', '.join(variant.alias for variant in method.variants)}")
        if method.max_nodes is not None:
            lines.append(f"{_INDENT}only for networks with up to {method.max_nodes} nodes")
        if missing := missing_packages(method):
            lines.append(f"{_INDENT}cannot be run: these packages are not installed: {', '.join(missing)}")

    return lines


def _details(method: DismantlingMethod | ReinsertionMethod) -> List[str]:
    lines = _summary(method)
    if method.description:
        lines += ["", *textwrap.wrap(method.description, 100)]
    if isinstance(method, DismantlingMethod) and method.variants:
        lines += ["", "Names:", *(f"{_INDENT}{variant.alias} = {variant.key}" for variant in method.variants)]
    if method.source:
        lines += ["", f"Source: {method.source}"]
    if method.license_file:
        lines += ["", f"License: {method.license_file}"]

    if method.citation:
        lines += ["", "Cite as:", method.citation.strip()]

    return lines


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = make_parser(__doc__, prog)
    parser.add_argument("names", nargs="*", metavar="METHOD", help="Methods to describe. By default, list all of them")
    args = parser.parse_args(argv)

    if args.names:
        methods = []
        for name in args.names:
            named = named_variants.get(name)
            method = named.method if named else dismantling_methods.get(name) or reinsertion_methods.get(name)
            if method is None:
                parser.error(f"there is no method {name}")
            methods.append(method)
        print("\n\n".join("\n".join(_details(method)) for method in dict.fromkeys(methods)))
        return

    def by_name(methods):
        return sorted(methods.values(), key=lambda method: method.key.lower())

    lines = ["DISMANTLING", ""]
    for method in by_name(dismantling_methods):
        lines += [*_summary(method), ""]
    lines += ["REINSERTION", ""]
    for method in by_name(reinsertion_methods):
        lines += [*_summary(method), ""]
    if unavailable_modules:
        lines += ["NOT AVAILABLE", ""]
        lines += [f"{name}: {reason}" for name, reason in unavailable_modules.items()]
    print("\n".join(lines).rstrip())


if __name__ == "__main__":
    main()
