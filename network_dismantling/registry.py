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
"""Registry of the dismantling and reinsertion methods, and of their variants.

A *method* is a registered function. A *variant* is what is actually run and stored: a method, the
value of its parameters and, optionally, a reinsertion method with its own parameters. Variants are
written as text on the command line and in the results::

    GND                                     no parameters
    CollectiveInfluence:l=2                 one value
    CollectiveInfluence:l=1,2               two variants
    CollectiveInfluence                     one variant for each value of the declared grid
    GND+smallest_component:order=degree     followed by a reinsertion
    GNDR                                    name of the previous one, see `DismantlingMethod.add_variant`

A parameter may only be there to be tuned on each network, as the trained model of GDM. Every value is
run and stored, but the result of the method is the best one: ``GDM`` is then a single variant, whose
runs are those of its `MethodVariant.candidates`, e.g. ``GDM:model=...``.
"""
import inspect
import logging
import re
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from graph_tool import Graph

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import REMOVAL_ORDERS, removal_scores
from network_dismantling.common.static_dismantlers import lcc_threshold_dismantler, threshold_dismantler

ParameterValue = Union[bool, int, float, str]
ParameterGrid = Mapping[str, Sequence[ParameterValue]]

# Arguments that every method receives
_RESERVED_NAMES = {
    "network", "removals", "removed", "stop_condition", "threshold", "network_name", "logger", "generator_args",
    "predictor", "dismantler", "sorting_function", "executor", "pool_size", "mp_manager",
}
# Target size of the LCC for a reinsertion: the one of the dismantling, or the size that the run
# without reinsertion reached, which may be smaller
REINSERTION_TARGETS = ("threshold", "reached")
# Strings must not contain the separators of the keys
_STRING_PATTERN = re.compile(r"[\w.\-]+")
# The `+` of a number like 1e+30 is not followed by a letter
_REINSERTION_SEPARATOR = re.compile(r"\+(?=[A-Za-z_])")


def _checked_grid(function: Callable, parameters: Optional[ParameterGrid]) -> Dict[str, Tuple[ParameterValue, ...]]:
    """Validate the grid of a method when it is registered, and not when it is run."""
    arguments = inspect.signature(function).parameters
    grid = {}
    for name, values in (parameters or {}).items():
        if name in _RESERVED_NAMES:
            raise ValueError(f"{function.__name__}: '{name}' cannot be the name of a parameter")
        if name not in arguments:
            # Otherwise it would end up in **kwargs, and be ignored
            raise ValueError(f"{function.__name__} has no argument '{name}'")
        if isinstance(values, str) or len(values) == 0:
            raise ValueError(f"{function.__name__}: the values of '{name}' must be a non-empty list")
        for value in values:
            if not isinstance(value, (bool, int, float, str)):
                raise ValueError(f"{function.__name__}: the value {value!r} of '{name}' is not a number or a string")
            if isinstance(value, str) and not _STRING_PATTERN.fullmatch(value):
                raise ValueError(f"{function.__name__}: the value {value!r} of '{name}' has invalid characters")
        if len({type(value) for value in values}) > 1:
            raise ValueError(f"{function.__name__}: the values of '{name}' have different types")
        grid[name] = tuple(values)

    return grid


def _format_value(value: ParameterValue) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def _parse_value(text: str, declared: ParameterValue, choices: Sequence[str]) -> ParameterValue:
    """Convert the text to the type of a declared value. If it is a string, it must be one of the choices."""
    if isinstance(declared, bool):
        if text.lower() not in {"true", "false"}:
            raise ValueError(f"'{text}' is not true or false")
        return text.lower() == "true"
    if isinstance(declared, str) and text not in choices:
        listed = ", ".join(choices[:10]) + (f", ... ({len(choices)} values)" if len(choices) > 10 else "")
        raise ValueError(f"'{text}' is not one of: {listed}")

    return type(declared)(text)


def format_key(name: str, parameters: Mapping[str, ParameterValue]) -> str:
    """Return the text that identifies a method with these parameters."""
    return ":".join([name, *(f"{key}={_format_value(parameters[key])}" for key in sorted(parameters))])


class _Method:
    """Metadata of a registered function. See the decorators in :mod:`network_dismantling._sorters`."""

    key: str
    function: Callable
    # Default values of the parameters. All their combinations are run, unless some are selected
    parameters: Dict[str, Tuple[ParameterValue, ...]]
    # Values accepted by the parameters that are strings
    choices: Dict[str, Tuple[str, ...]]

    name: str | None = None
    short_name: str | None = None

    description: str | None = None
    citation: str | None = None
    authors: Union[str, List[str]] | None = None
    source: str | None = None

    license_file: Path | None = None
    citation_file: Path | None = None

    def __init__(
            self,
            function: Callable,
            short_name: str,
            parameters: Optional[ParameterGrid] = None,
            choices: Optional[Mapping[str, Sequence[str]]] = None,
            **kwargs,
    ):
        if not isinstance(short_name, str):
            raise RuntimeError(f"Short name not defined for {function.__name__}")

        self.key = function.__name__
        self.function = function
        self.short_name = short_name
        self.parameters = _checked_grid(function, parameters)
        self.choices = {name: values for name, values in self.parameters.items() if isinstance(values[0], str)}
        for name, values in (choices or {}).items():
            if name not in self.choices:
                raise ValueError(f"{self.key} has no parameter '{name}' whose values are strings")
            if not set(self.choices[name]) <= set(values):
                raise ValueError(f"{self.key}: some values of '{name}' are not among its choices")
            self.choices[name] = tuple(values)

        for key, value in kwargs.items():
            setattr(self, key, value)

        if self.name is None:
            self.name = self.key

    def __repr__(self) -> str:
        return f"{type(self).__name__}(key={self.key!r}, name={self.name!r})"


class ReinsertionMethod(_Method):
    """A registered reinsertion algorithm.

    The function receives ``network``, ``removed`` (vertices, in order of removal),
    ``stop_condition``, ``logger`` and its parameters, and returns the vertices to put back.

    All the reinsertion methods have two more parameters:

    - ``order``: how the nodes left are then removed. It changes the LCC curve, but not the number of
      removals. See :func:`~network_dismantling.common.reinsertion.removal_scores`.
    - ``target``: see :data:`REINSERTION_TARGETS`. Only the first is tried by default.
    """

    def __init__(self, function: Callable, short_name: str, **kwargs):
        super().__init__(function, short_name, **kwargs)
        for name, values, choices in [
            ("order", REMOVAL_ORDERS, REMOVAL_ORDERS),
            ("target", REINSERTION_TARGETS[:1], REINSERTION_TARGETS),
        ]:
            if name in self.parameters:
                raise ValueError(f"{self.key}: '{name}' is already a parameter of every reinsertion method")
            self.parameters[name] = values
            self.choices[name] = choices

    def __call__(
            self,
            network: Graph,
            removals: Sequence[int],
            stop_condition: int,
            order: str = "degree",
            logger: logging.Logger = logging.getLogger("dummy"),
            **parameters,
    ) -> np.ndarray:
        """Reduce a set of removed nodes.

        Args:
            network: The whole network.
            removals: Static IDs of the removed nodes, in order of removal.
            stop_condition: Target size of the LCC.
            order: How the nodes left are removed.
            logger: Logger instance.
            **parameters: Parameters of the algorithm.

        Returns:
            The scores of the vertices, to pass to a dismantler: the highest is removed first, 0
            marks the nodes that are not removed.

        Raises:
            ValueError: If a removed node does not exist or is repeated.
        """
        static_id = network.vertex_properties["static_id"].a
        vertex_of = {node_id: vertex for vertex, node_id in enumerate(static_id.tolist())}
        try:
            removed = np.array([vertex_of[int(node_id)] for node_id in removals], dtype=np.int64)
        except KeyError as e:
            raise ValueError(f"Node {e} was removed, but it is not in the network") from None

        reinserted = self.function(
            network=network, removed=removed, stop_condition=stop_condition, logger=logger, **parameters,
        )
        logger.debug(f"{self.short_name} put back {len(reinserted)} of the {len(removed)} removed nodes")

        return removal_scores(network, removed, reinserted, order)


class DismantlingMethod(_Method):
    """A registered dismantling algorithm."""

    method_type: str | None = None  # e.g. "heuristic", "ml_based", "spectral", "optimization"
    dynamic: bool | None = None
    includes_reinsertion: bool = False

    # Key of the method whose removals this one needs. It receives them, as a list of static IDs,
    # in an argument with that name
    depends_on: str | None = None
    required_imports: List[str]

    # Parameter to tune on each network: the result of the method is the run with the lowest AUC
    best_of: str | None = None
    # Whether the nodes outside the LCC are skipped. It also applies after a reinsertion
    lcc_only: bool = False

    plot_color: str | None = None
    plot_marker: str | None = None

    def __init__(self, function: Callable, short_name: str, **kwargs):
        self.required_imports = []
        super().__init__(function, short_name, **kwargs)

        if isinstance(self.depends_on, DismantlingMethod):
            self.depends_on = self.depends_on.key
        if self.best_of is not None and self.best_of not in self.parameters:
            raise ValueError(f"{self.key} has no parameter '{self.best_of}'")

    def __call__(self, *args, **kwargs):
        output = self.function(*args, **kwargs)

        output["static"] = not self.dynamic
        output["heuristic"] = self.key

        return output

    def add_variant(
            self,
            alias: str,
            parameters: Optional[Mapping[str, ParameterValue]] = None,
            reinsertion: Optional[ReinsertionMethod] = None,
            reinsertion_parameters: Optional[Mapping[str, ParameterValue]] = None,
            **metadata,
    ) -> "MethodVariant":
        """Give a name, and optionally other metadata, to a variant of this method.

        The variant is not a new experiment: it only gets a shorter name for the command line, the
        plots and the tables.

        Args:
            alias: Name of the variant.
            parameters: Value of all the parameters, except ``best_of``.
            reinsertion: Reinsertion method to run on the removals of this method.
            reinsertion_parameters: Value of all the parameters of the reinsertion.
            **metadata: ``name``, ``short_name`` and ``plot_color``, if the default is not good.

        Raises:
            ValueError: If the alias is already used, or some parameters are missing or unknown.
        """
        if alias in dismantling_methods or alias in named_variants:
            raise ValueError(f"The name {alias} is already used")

        variant = MethodVariant(self, dict(parameters or {}), reinsertion, dict(reinsertion_parameters or {}),
                                alias=alias, **metadata)
        named_variants[alias] = variant

        return variant


@dataclass(frozen=True)
class MethodVariant:
    """A method with a value for each of its parameters, and an optional reinsertion.

    Only the parameter ``best_of`` of the method can be missing. The variant then stands for the best
    of its :attr:`candidates`, and cannot be run.
    """

    method: DismantlingMethod
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)
    reinsertion: Optional[ReinsertionMethod] = None
    reinsertion_parameters: Mapping[str, ParameterValue] = field(default_factory=dict)

    alias: Optional[str] = None
    name: Optional[str] = None
    short_name: Optional[str] = None
    plot_color: Optional[str] = None

    def __post_init__(self):
        for method, parameters in [(self.method, self.parameters), (self.reinsertion, self.reinsertion_parameters)]:
            declared = set() if method is None else set(method.parameters)
            optional = {self.method.best_of} if method is self.method else set()
            if not declared - optional <= set(parameters) <= declared:
                raise ValueError(f"{'The reinsertion' if method is None else method.key} needs a value for: "
                                 f"{', '.join(sorted(declared)) or 'nothing'}. Got: {dict(parameters)}")

        for attribute in ("name", "short_name"):
            if getattr(self, attribute) is None:
                object.__setattr__(self, attribute, self._default_label(attribute))
        if self.plot_color is None:
            object.__setattr__(self, "plot_color", self.method.plot_color)

    def _default_label(self, attribute: str) -> str:
        def with_values(label: str, parameters: Mapping[str, ParameterValue]) -> str:
            values = ", ".join(f"{key}={_format_value(value)}" for key, value in parameters.items())
            return f"{label} ({values})" if values else label

        label = with_values(getattr(self.method, attribute), self.parameters)
        if self.reinsertion is None:
            return label
        if self.alias is not None:
            return f"{label} + Reinsertion" if attribute == "name" else f"{label} +R"

        reinsertion = with_values(getattr(self.reinsertion, attribute), self.reinsertion_parameters)

        return f"{label} + {reinsertion}" if attribute == "name" else f"{label} +{reinsertion}"

    @property
    def reinsertion_key(self) -> Optional[str]:
        """Text that identifies the reinsertion, or None."""
        if self.reinsertion is None:
            return None

        return format_key(self.reinsertion.key, self.reinsertion_parameters)

    @property
    def key(self) -> str:
        """Text that identifies the variant. It does not depend on its name."""
        return make_variant_key(self.method.key, self.parameters, self.reinsertion_key)

    @property
    def candidates(self) -> List["MethodVariant"]:
        """Variants to run: this one, or one for each value of the parameter ``best_of``."""
        parameter = self.method.best_of
        if parameter is None or parameter in self.parameters:
            return [self]

        return [
            replace(
                self,
                parameters={**self.parameters, parameter: value},
                alias=None,
                name=f"{self.name} ({parameter}={value})",
                short_name=f"{self.short_name} ({parameter}={value})",
            )
            for value in self.method.parameters[parameter]
        ]

    @property
    def includes_reinsertion(self) -> bool:
        return self.reinsertion is not None or self.method.includes_reinsertion

    @property
    def dependency(self) -> Optional["MethodVariant"]:
        """Variant whose removals are needed by this one, or None.

        Raises:
            KeyError: If it is not registered.
            ValueError: If the method depends on another one, but not on a specific variant.
        """
        if self.reinsertion is not None:
            return _named(MethodVariant(self.method, self.parameters))
        if self.method.depends_on is None:
            return None

        variants = [
            candidate for variant in select_variants(self.method.depends_on) for candidate in variant.candidates
        ]
        if len(variants) > 1:
            raise ValueError(f"{self.method.key} depends on {self.method.depends_on}, which has {len(variants)} "
                             f"variants: choose one")

        return variants[0]

    def run(
            self,
            network: Graph,
            stop_condition: int,
            dependency_removals: Optional[Sequence[int]] = None,
            dependency_lcc_size: Optional[int] = None,
            logger: logging.Logger = logging.getLogger("dummy"),
            **kwargs,
    ) -> Any:
        """Dismantle a network.

        Args:
            network: The network. It may be modified.
            stop_condition: Target size of the LCC.
            dependency_removals: Static IDs of the nodes removed by the :attr:`dependency`, in order.
            dependency_lcc_size: Size of the LCC after those removals.
            logger: Logger instance.
            **kwargs: Other arguments for the method.

        Returns:
            The output of the method, a mapping or a DataFrame.

        Raises:
            ValueError: If the variant has many :attr:`candidates`.
        """
        if self.method.best_of is not None and self.method.best_of not in self.parameters:
            raise ValueError(f"{self.key} has no value for '{self.method.best_of}': run its candidates")
        if self.reinsertion is not None:
            return self._run_reinsertion(network, stop_condition, dependency_removals, dependency_lcc_size, logger)

        arguments = {**kwargs, **self.parameters}
        if self.method.depends_on is not None:
            arguments[self.dependency.method.key] = dependency_removals

        return self.method(
            network=network,
            stop_condition=stop_condition,
            generator_args={"stop_condition": stop_condition, **arguments},
            logger=logger,
            **arguments,
        )

    def _run_reinsertion(self, network, stop_condition, removals, reached_lcc_size, logger):
        parameters = dict(self.reinsertion_parameters)
        if parameters.pop("target") == "reached":
            stop_condition = min(stop_condition, reached_lcc_size)

        @dismantler_wrapper(dismantler=lcc_threshold_dismantler if self.method.lcc_only else threshold_dismantler)
        def scores(network, **_):
            return self.reinsertion(network, removals, stop_condition, logger=logger, **parameters)

        return scores(network=network, stop_condition=stop_condition, logger=logger)


dismantling_methods: Dict[str, DismantlingMethod] = {}
reinsertion_methods: Dict[str, ReinsertionMethod] = {}
named_variants: Dict[str, MethodVariant] = {}


def make_variant_key(
        method: str,
        parameters: Mapping[str, ParameterValue],
        reinsertion_key: Optional[str] = None,
) -> str:
    """Return the key of a variant, whose method may not be registered (e.g. PyTorch is missing)."""
    key = format_key(method, parameters)

    return key if reinsertion_key is None else f"{key}+{reinsertion_key}"


def _parse_method(text: str, methods: Mapping[str, _Method]) -> Tuple[_Method, List[Dict[str, ParameterValue]]]:
    """Parse ``name:parameter=value,value:...`` and return the method and its candidates."""
    name, *assignments = text.split(":")
    if name not in methods:
        raise KeyError(name)
    method = methods[name]

    selected = {}
    for assignment in assignments:
        parameter, separator, values = assignment.partition("=")
        if not separator or not values:
            raise ValueError(f"'{assignment}' in '{text}' is not like parameter=value")
        if parameter not in method.parameters:
            raise ValueError(f"{name} has no parameter '{parameter}'. "
                             f"Its parameters are: {', '.join(method.parameters) or 'none'}")
        try:
            selected[parameter] = [
                _parse_value(value, method.parameters[parameter][0], method.choices.get(parameter, ()))
                for value in values.split(",")
            ]
        except ValueError as e:
            raise ValueError(f"Wrong value for '{parameter}' in '{text}': {e}") from None

    # Parameters that are not selected take all their declared values, but `best_of` is left open
    grid = {**method.parameters, **selected}
    best_of = getattr(method, "best_of", None)
    if best_of not in selected:
        grid.pop(best_of, None)

    return method, [dict(zip(grid, values)) for values in product(*grid.values())]


def select_variants(text: str) -> List[MethodVariant]:
    """Return the variants described by a text. See the module for the syntax.

    Raises:
        KeyError: If a method does not exist. The argument is its name.
        ValueError: If the text is not valid.
    """
    method_text, *reinsertion_texts = _REINSERTION_SEPARATOR.split(text)
    if len(reinsertion_texts) > 1:
        raise ValueError(f"More than one reinsertion in '{text}'")

    if method_text in named_variants:
        sources = [named_variants[method_text]]
        if not reinsertion_texts:
            return sources
        if sources[0].reinsertion is not None:
            raise ValueError(f"{method_text} already has a reinsertion")
    else:
        method, candidates = _parse_method(method_text, dismantling_methods)
        sources = [_named(MethodVariant(method, parameters)) for parameters in candidates]

    if not reinsertion_texts:
        return sources

    reinsertion, candidates = _parse_method(reinsertion_texts[0], reinsertion_methods)

    return [
        _named(MethodVariant(source.method, source.parameters, reinsertion, parameters))
        for source in sources
        for parameters in candidates
    ]


def _named(variant: MethodVariant) -> MethodVariant:
    """Return the variant with its registered name and metadata, if any."""
    return next((named for named in named_variants.values() if named.key == variant.key), variant)


def find_variant(text: str) -> MethodVariant:
    """Return the only variant with this key or alias.

    Raises:
        KeyError: If there is none, or more than one.
    """
    try:
        [variant] = select_variants(text)
    except ValueError as e:
        raise KeyError(text) from e

    return variant


def find_result(
        method: str,
        parameters: Mapping[str, ParameterValue],
        reinsertion_key: Optional[str] = None,
) -> MethodVariant:
    """Return the variant to which a stored run belongs: the parameter ``best_of`` is ignored.

    Raises:
        KeyError: If the method is not registered, or its parameters have changed.
    """
    best_of = dismantling_methods[method].best_of
    parameters = {name: value for name, value in parameters.items() if name != best_of}

    return find_variant(make_variant_key(method, parameters, reinsertion_key))


def all_variants() -> List[MethodVariant]:
    """Return the whole grid of all the methods, and the named variants that are not in it."""
    variants = [variant for key in dismantling_methods for variant in select_variants(key)]

    return list({variant.key: variant for variant in [*variants, *named_variants.values()]}.values())
