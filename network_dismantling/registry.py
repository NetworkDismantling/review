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

    degree                                  no parameters
    CollectiveInfluence:l=2                 one value
    CollectiveInfluence:l=1,2               two variants
    CollectiveInfluence                     one variant for each value of the declared grid
    GND+smallest_component:order=degree     followed by a reinsertion
    GNDR                                    name of the previous one, see `Variant`
    GNDR:seed=1                             the same, with another value for one of its parameters
    CoreGDM                                 with the reinsertion that is part of the method, if any
    CoreGDM+none                            without it

The values are checked when the text is read, see `Parameter`.

Some parameters may only be there to be tuned on each network, as those of the models of GDM (see
`DismantlingMethod.best_of`). All their combinations are run and stored, but the result of the method is
the best one: ``GDM`` is then a single variant, whose runs are those of its `MethodVariant.candidates`.
``GDM:heads=5_5`` is the best of the models with those heads.
"""
import inspect
import logging
import math
import re
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from graph_tool import Graph

from network_dismantling.common.dismantlers import dismantler_wrapper
from network_dismantling.common.reinsertion import NO_REINSERTION, REMOVAL_ORDERS, removal_scores
from network_dismantling.common.static_dismantlers import lcc_threshold_dismantler, threshold_dismantler

_logger = logging.getLogger(__name__)

ParameterValue = Union[bool, int, float, str]
_TYPE_NAMES = {bool: "true or false", int: "an integer", float: "a decimal number", str: "a string"}

# Arguments that every method receives
_RESERVED_NAMES = {
    "network", "removals", "removed", "stop_condition", "threshold", "network_name", "logger", "generator_args",
    "predictor", "dismantler", "sorting_function", "num_threads",
}
# Target size of the LCC for a reinsertion: the one of the dismantling, or the size that the run
# without reinsertion reached, which may be smaller
REINSERTION_TARGETS = ("threshold", "reached")
# Strings must not contain the separators of the keys
_STRING_PATTERN = re.compile(r"[\w.\-]+")
# The `+` of a number like 1e+30 is not followed by a letter
_REINSERTION_SEPARATOR = re.compile(r"\+(?=[A-Za-z_])")


@dataclass(frozen=True)
class Parameter:
    """An argument of a method that can be chosen, with the values that it accepts.

    Attributes:
        values: Default values. All of them are run, unless some are selected. They set the type.
        choices: Values accepted. By default, a string must be one of ``values``.
        minimum: Lowest number accepted.
        maximum: Highest number accepted.

    Raises:
        ValueError: If the description is not valid.
    """

    values: Sequence[ParameterValue]
    choices: Optional[Sequence[ParameterValue]] = None
    minimum: Union[int, float, None] = None
    maximum: Union[int, float, None] = None

    def __post_init__(self):
        for attribute in ("values", "choices"):
            values = getattr(self, attribute)
            if values is None:
                continue
            if isinstance(values, str) or len(values) == 0:
                raise ValueError(f"the {attribute} must be a non-empty list")
            object.__setattr__(self, attribute, tuple(values))

        for value in (*self.values, *(self.choices or ())):
            if not isinstance(value, (bool, int, float, str)):
                raise ValueError(f"the value {value!r} is not a number or a string")
            if isinstance(value, str) and not _STRING_PATTERN.fullmatch(value):
                raise ValueError(f"the value {value!r} has invalid characters")
            if type(value) is not self.type:
                raise ValueError("the values have different types")
        if self.type in (bool, str) and (self.minimum, self.maximum) != (None, None):
            raise ValueError("only numbers can have a minimum and a maximum")

        if self.choices is None and self.type is str:
            object.__setattr__(self, "choices", self.values)
        for value in self.values:
            self.check(value)

    @property
    def type(self) -> type:
        return type(self.values[0])

    def parse(self, text: str) -> ParameterValue:
        """Convert a text to a value.

        Raises:
            ValueError: If it is not one of the values accepted.
        """
        if self.type is bool:
            if text.lower() not in {"true", "false"}:
                raise ValueError(f"'{text}' is not true or false")
            return text.lower() == "true"

        try:
            value = self.type(text)
        except ValueError:
            raise ValueError(f"'{text}' is not {_TYPE_NAMES[self.type]}") from None
        self.check(value)

        return value

    def check(self, value: ParameterValue) -> None:
        """Check a value.

        Raises:
            ValueError: If it is not one of the values accepted. The type must be the same, because 1
                and 1.0 would be two different runs.
        """
        if type(value) is not self.type:
            raise ValueError(f"{value!r} is not {_TYPE_NAMES[self.type]}")
        if self.choices is not None and value not in self.choices:
            listed = ", ".join(_format_value(choice) for choice in self.choices[:10])
            if len(self.choices) > 10:
                listed += f", ... ({len(self.choices)} values)"
            raise ValueError(f"'{_format_value(value)}' is not one of: {listed}")
        if self.type is float and not math.isfinite(value):
            raise ValueError(f"{value} is not a finite number")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{value} is less than {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{value} is greater than {self.maximum}")


ParameterGrid = Mapping[str, Union[Parameter, Sequence[ParameterValue]]]


def _checked_grid(function: Callable, parameters: Optional[ParameterGrid]) -> Dict[str, Parameter]:
    """Validate the parameters of a method when it is registered, and not when it is run."""
    arguments = inspect.signature(function).parameters
    grid = {}
    for name, parameter in (parameters or {}).items():
        if name in _RESERVED_NAMES:
            raise ValueError(f"{function.__name__}: '{name}' cannot be the name of a parameter")
        if name not in arguments:
            # Otherwise it would end up in **kwargs, and be ignored
            raise ValueError(f"{function.__name__} has no argument '{name}'")
        try:
            grid[name] = parameter if isinstance(parameter, Parameter) else Parameter(parameter)
        except ValueError as e:
            raise ValueError(f"{function.__name__}, parameter '{name}': {e}") from None

    return grid


def _format_value(value: ParameterValue) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def format_key(name: str, parameters: Mapping[str, ParameterValue]) -> str:
    """Return the text that identifies a method with these parameters."""
    return ":".join([name, *(f"{key}={_format_value(parameters[key])}" for key in sorted(parameters))])


def _source_folder(function: Callable) -> Path:
    return Path(inspect.getfile(inspect.unwrap(function))).resolve().parent


class _Method:
    """A function with its metadata."""

    key: str
    function: Callable
    # All the combinations of their default values are run, unless some are selected
    parameters: Dict[str, Parameter]

    name: str
    short_name: str

    description: str | None = None
    authors: Union[str, List[str]] | None = None
    # Link to the original code or to the paper
    source: str | None = None
    # Taken from the files `LICENSE` and `CITATION.*` in the folder of the function, if any
    license_file: Path | None = None
    citation_file: Path | None = None
    citation: str | None = None

    def __init__(
            self,
            function: Callable,
            short_name: str,
            key: Optional[str] = None,
            name: Optional[str] = None,
            parameters: Optional[ParameterGrid] = None,
            **metadata,
    ):
        if not isinstance(short_name, str):
            raise ValueError(f"Short name not defined for {function.__name__}")

        self.key = key or function.__name__
        self.function = function
        self.name = name or self.key
        self.short_name = short_name
        self.parameters = _checked_grid(function, parameters)

        for attribute, value in metadata.items():
            if not hasattr(type(self), attribute):
                raise TypeError(f"{self.key}: unknown argument '{attribute}'")
            setattr(self, attribute, value)

        folder = _source_folder(function)
        if self.license_file is None:
            self.license_file = next(folder.glob("LICENSE"), None)
        if self.citation is None:
            self.citation_file = next(folder.glob("CITATION.*"), None)
            self.citation = self.citation_file.read_text().strip() if self.citation_file else ""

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

    The arguments are those of :class:`DismantlingMethod` that describe a function: ``short_name``,
    ``key``, ``name``, ``parameters``, ``description``, ``citation``, ``authors``, ``source``.
    """

    def __init__(self, function: Callable, short_name: str, **kwargs):
        super().__init__(function, short_name, **kwargs)
        if self.key == NO_REINSERTION:
            raise ValueError(f"'{NO_REINSERTION}' cannot be the name of a reinsertion method")
        for name, parameter in {
            "order": Parameter(REMOVAL_ORDERS),
            "target": Parameter(REINSERTION_TARGETS[:1], choices=REINSERTION_TARGETS),
        }.items():
            if name in self.parameters:
                raise ValueError(f"{self.key}: '{name}' is already a parameter of every reinsertion method")
            self.parameters[name] = parameter

    def variant(self, **parameters: ParameterValue) -> "ReinsertionVariant":
        """Return this method with a value for each of its parameters."""
        return ReinsertionVariant(self, parameters)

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


def _check_parameters(method: _Method, parameters: Mapping[str, ParameterValue], optional: Sequence[str] = ()) -> None:
    declared = set(method.parameters)
    if not declared - set(optional) <= set(parameters) <= declared:
        raise ValueError(f"{method.key} needs a value for: {', '.join(sorted(declared)) or 'nothing'}. "
                         f"Got: {dict(parameters)}")
    _check_values(method, parameters)


def _check_values(method: _Method, parameters: Mapping[str, ParameterValue]) -> None:
    for name, value in parameters.items():
        try:
            method.parameters[name].check(value)
        except ValueError as e:
            raise ValueError(f"Wrong value for '{name}' of {method.key}: {e}") from None


def _to_show(method: _Method, parameters: Mapping[str, ParameterValue]) -> Dict[str, ParameterValue]:
    """Leave out the parameters whose only default value is the one chosen: the method is run like that."""
    return {name: value for name, value in parameters.items() if method.parameters[name].values != (value,)}


def _format_label(method: _Method, parameters: Mapping[str, ParameterValue]) -> str:
    """Return the values to add to the name of a method, e.g. `` (l=2)``."""
    values = ", ".join(f"{name}={_format_value(value)}" for name, value in _to_show(method, parameters).items())

    return f" ({values})" if values else ""


@dataclass(frozen=True)
class ReinsertionVariant:
    """A reinsertion method with a value for each of its parameters."""

    method: ReinsertionMethod
    parameters: Mapping[str, ParameterValue]

    def __post_init__(self):
        _check_parameters(self.method, self.parameters)

    @property
    def key(self) -> str:
        """Text that identifies the reinsertion."""
        return format_key(self.method.key, self.parameters)


@dataclass(frozen=True)
class Variant:
    """Name, and optionally other metadata, of a variant that is often used.

    It is not a new experiment: the name is a shortcut for the command line, the plots and the tables.

    Attributes:
        alias: Name of the variant, for the command line.
        parameters: Value of all the parameters of the method. Those in ``best_of`` are optional.
        reinsertion: Reinsertion to run on the removals of the method, or None. By default, the one
            that is part of the method, if any.
        name: Human-readable name.
        short_name: Name for the plots and the tables.
        plot_color: Suggested color, by default that of the method. See :mod:`~network_dismantling.plot_theme`.
    """

    alias: str
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)
    reinsertion: Union[ReinsertionVariant, None, Literal["default"]] = "default"
    name: Optional[str] = None
    short_name: Optional[str] = None
    plot_color: Optional[str] = None


class DismantlingMethod(_Method):
    """A dismantling algorithm, as its authors made it, and the names of its variants.

    Usually it is created and registered with the decorator
    :func:`~network_dismantling._sorters.dismantling_method`. Otherwise, use
    :func:`register_dismantling_method`.

    Args:
        function: It receives the network, the parameters and the target size of the LCC. See
            :func:`~network_dismantling.common.dismantlers.dismantler_wrapper`.
        short_name: Name for the plots and the tables.
        key: Name for the command line and the results. By default, the one of the function.
        name: Human-readable name.
        parameters: Arguments of the function to explore, with their values, e.g.
            ``{"l": [1, 2, 3]}``. Every combination is run and stored separately. Other values can be
            chosen on the command line: use :class:`Parameter` to say which ones are accepted. Arguments
            that are not listed are not stored.
        reinsertion: Reinsertion method, with its parameters, that is part of the algorithm. The run
            without it is also stored.
        variants: Names of the variants that are often used.
        **metadata: Any other attribute of the class.

    Raises:
        TypeError: If an argument does not exist.
        ValueError: If the parameters or the variants are not valid.
    """

    method_type: str | None = None  # e.g. "heuristic", "ml_based", "spectral", "optimization"
    dynamic: bool | None = None
    # Whether the function itself does a reinsertion, that cannot be separated
    includes_reinsertion: bool = False

    # Key of the method whose removals this one needs. It receives them, as a list of static IDs,
    # in an argument with that name. For a reinsertion use `reinsertion` instead
    depends_on: str | None = None
    # Packages that the function needs, e.g. PyTorch
    required_imports: Sequence[str] = ()

    # Parameters to tune on each network: the result of the method is the run with the lowest AUC
    best_of: Sequence[str] = ()
    # The combinations of their values that can be run, if not all. E.g. the models that were trained
    combinations: Sequence[Mapping[str, ParameterValue]] | None = None
    # Whether the nodes outside the LCC are skipped. It also applies after a reinsertion
    lcc_only: bool = False
    # Size of the largest network that it accepts. It is not run on the others
    max_nodes: int | None = None

    # Suggested color, if the method is not in `plot_theme.py`
    plot_color: str | None = None

    reinsertion: Optional[ReinsertionVariant]
    variants: List["MethodVariant"]

    def __init__(
            self,
            function: Callable,
            short_name: str,
            reinsertion: Optional[ReinsertionVariant] = None,
            variants: Sequence[Variant] = (),
            **kwargs,
    ):
        super().__init__(function, short_name, **kwargs)

        if isinstance(self.depends_on, DismantlingMethod):
            self.depends_on = self.depends_on.key
        if isinstance(self.best_of, str):
            raise ValueError(f"{self.key}: 'best_of' must be a list of parameters")
        for name in self.best_of:
            if name not in self.parameters:
                raise ValueError(f"{self.key} has no parameter '{name}'")
        for combination in self.combinations or ():
            if set(combination) != set(self.best_of):
                raise ValueError(f"{self.key}: the combination {dict(combination)} is not of the parameters to tune")
            _check_values(self, combination)

        self.reinsertion = reinsertion
        self.variants = [
            MethodVariant(
                method=self,
                parameters=variant.parameters,
                reinsertion=self.reinsertion if variant.reinsertion == "default" else variant.reinsertion,
                alias=variant.alias,
                name=variant.name,
                short_name=variant.short_name,
                plot_color=variant.plot_color,
            )
            for variant in variants
        ]

    def tuned_combinations(self, selected: Mapping[str, ParameterValue]) -> List[Dict[str, ParameterValue]]:
        """Return the combinations of the parameters to tune that have the selected values.

        The others take their default values. If there is no such combination, they take any value.
        """
        if self.combinations is None:
            grid = {
                name: [selected[name]] if name in selected else self.parameters[name].values for name in self.best_of
            }
            return [dict(zip(grid, values)) for values in product(*grid.values())]

        matching = [
            dict(combination) for combination in self.combinations
            if all(combination[name] == value for name, value in selected.items() if name in combination)
        ]
        default = [
            combination for combination in matching
            if all(value in self.parameters[name].values for name, value in combination.items() if name not in selected)
        ]

        return default or matching

    def __call__(self, *args, **kwargs):
        output = self.function(*args, **kwargs)

        output["static"] = not self.dynamic
        output["heuristic"] = self.key

        return output


@dataclass(frozen=True)
class MethodVariant:
    """A method with a value for each of its parameters, and an optional reinsertion.

    Only the parameters ``best_of`` of the method can be missing. The variant then stands for the best
    of its :attr:`candidates`, and cannot be run.
    """

    method: DismantlingMethod
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)
    reinsertion: Optional[ReinsertionVariant] = None

    alias: Optional[str] = None
    name: Optional[str] = None
    short_name: Optional[str] = None
    plot_color: Optional[str] = None

    def __post_init__(self):
        _check_parameters(self.method, self.parameters, optional=self.method.best_of)
        if not self.method.tuned_combinations(self.parameters):
            raise ValueError(f"{self.method.key} cannot be run with this combination of values: "
                             f"{format_key(self.method.key, self.parameters)}")

        for attribute in ("name", "short_name"):
            if getattr(self, attribute) is None:
                object.__setattr__(self, attribute, self._default_label(attribute))
        if self.plot_color is None:
            object.__setattr__(self, "plot_color", self.method.plot_color)

    def _default_label(self, attribute: str) -> str:
        label = getattr(self.method, attribute) + _format_label(self.method, self.parameters)
        if self.reinsertion == self.method.reinsertion:
            return label
        if self.reinsertion is None:
            return f"{label} without reinsertion" if attribute == "name" else f"{label} -R"
        if self.alias is not None:
            return f"{label} + Reinsertion" if attribute == "name" else f"{label} +R"

        reinsertion = getattr(self.reinsertion.method, attribute) + _format_label(
            self.reinsertion.method, self.reinsertion.parameters
        )

        return f"{label} + {reinsertion}" if attribute == "name" else f"{label} +{reinsertion}"

    @property
    def reinsertion_key(self) -> Optional[str]:
        """Text that identifies the reinsertion, or None.

        If it is part of the method but is not done, it is :data:`NO_REINSERTION`: the results say it
        even where the method is not registered.
        """
        if self.reinsertion is None:
            return None if self.method.reinsertion is None else NO_REINSERTION

        return self.reinsertion.key

    @property
    def key(self) -> str:
        """Text that identifies the variant. It does not depend on its name."""
        return make_variant_key(self.method.key, self.parameters, self.reinsertion_key)

    @property
    def short_key(self) -> str:
        """Shortest text that selects the variant: its name, or the key without what is set by default."""
        if self.alias is not None:
            return self.alias
        key = format_key(self.method.key, _to_show(self.method, self.parameters))
        if self.reinsertion == self.method.reinsertion:
            return key
        if self.reinsertion is None:
            return f"{key}+{NO_REINSERTION}"

        reinsertion = self.reinsertion

        return f"{key}+{format_key(reinsertion.method.key, _to_show(reinsertion.method, reinsertion.parameters))}"

    @property
    def candidates(self) -> List["MethodVariant"]:
        """Variants to run: this one, or one for each combination of the parameters to tune."""
        missing = self._parameters_to_tune
        if not missing:
            return [self]

        candidates = []
        for combination in self.method.tuned_combinations(self.parameters):
            values = {name: combination[name] for name in missing}
            suffix = _format_label(self.method, values)
            candidates.append(replace(
                self,
                parameters={**self.parameters, **values},
                alias=None,
                name=f"{self.name}{suffix}",
                short_name=f"{self.short_name}{suffix}",
            ))

        return candidates

    @property
    def _parameters_to_tune(self) -> List[str]:
        return [name for name in self.method.best_of if name not in self.parameters]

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
            **kwargs: Other arguments for the method, e.g. ``num_threads``.

        Returns:
            The output of the method, a mapping or a DataFrame.

        Raises:
            ValueError: If the variant has many :attr:`candidates`.
        """
        if self._parameters_to_tune:
            raise ValueError(f"{self.key} has no value for: {', '.join(self._parameters_to_tune)}. Run its candidates")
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
        parameters = dict(self.reinsertion.parameters)
        if parameters.pop("target") == "reached":
            stop_condition = min(stop_condition, reached_lcc_size)

        @dismantler_wrapper(dismantler=lcc_threshold_dismantler if self.method.lcc_only else threshold_dismantler)
        def scores(network, **_):
            return self.reinsertion.method(network, removals, stop_condition, logger=logger, **parameters)

        return scores(network=network, stop_condition=stop_condition, logger=logger)


dismantling_methods: Dict[str, DismantlingMethod] = {}
reinsertion_methods: Dict[str, ReinsertionMethod] = {}
named_variants: Dict[str, MethodVariant] = {}


def register_dismantling_method(method: DismantlingMethod) -> None:
    """Make a method, and the names of its variants, available to the command line and to the results.

    Raises:
        ValueError: If a name is already used by another method.
    """
    previous = dismantling_methods.get(method.key)
    others = {alias for alias, variant in named_variants.items() if variant.method is not previous}
    used = others | set(dismantling_methods) | {method.key}
    if method.key in others:
        raise ValueError(f"The name {method.key} is already used")
    for variant in method.variants:
        if variant.alias in used:
            raise ValueError(f"The name {variant.alias} is already used")
        used.add(variant.alias)

    if previous is not None:
        _logger.warning(f"{method.key} from {method.function.__module__} replaces the method with the same name "
                        f"from {previous.function.__module__}")
        for variant in previous.variants:
            named_variants.pop(variant.alias, None)

    dismantling_methods[method.key] = method
    named_variants.update((variant.alias, variant) for variant in method.variants)


def register_reinsertion_method(method: ReinsertionMethod) -> None:
    """Make a reinsertion method available to the command line and to the results."""
    if method.key in reinsertion_methods:
        _logger.warning(f"{method.key} from {method.function.__module__} replaces the reinsertion with the same name "
                        f"from {reinsertion_methods[method.key].function.__module__}")

    reinsertion_methods[method.key] = method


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
    selected = _parse_values(text, method, assignments)

    # Parameters that are not selected take all their declared values, but those to tune are left open
    grid = {**{name: parameter.values for name, parameter in method.parameters.items()}, **selected}
    for name in getattr(method, "best_of", ()):
        if name not in selected:
            del grid[name]

    return method, [dict(zip(grid, values)) for values in product(*grid.values())]


def _parse_values(text: str, method: _Method, assignments: Sequence[str]) -> Dict[str, List[ParameterValue]]:
    """Parse each ``parameter=value,value`` of a text."""
    selected = {}
    for assignment in assignments:
        parameter, separator, values = assignment.partition("=")
        if not separator or not values:
            raise ValueError(f"'{assignment}' in '{text}' is not like parameter=value")
        if parameter not in method.parameters:
            raise ValueError(f"{method.key} has no parameter '{parameter}'. "
                             f"Its parameters are: {', '.join(method.parameters) or 'none'}")
        try:
            selected[parameter] = [method.parameters[parameter].parse(value) for value in values.split(",")]
        except ValueError as e:
            raise ValueError(f"Wrong value for '{parameter}' in '{text}': {e}") from None

    return selected


def _parse_named_variant(text: str) -> Tuple[MethodVariant, List[Dict[str, ParameterValue]]]:
    """Same as `_parse_method`, for the alias of a variant. The values that make the variant cannot be changed."""
    name, *assignments = text.split(":")
    variant = named_variants[name]
    selected = _parse_values(text, variant.method, assignments)
    for parameter in _to_show(variant.method, variant.parameters):
        if parameter in selected:
            raise ValueError(f"'{parameter}' is already set by {name}: use {variant.method.key} instead")

    grid = {**{parameter: [value] for parameter, value in variant.parameters.items()}, **selected}

    return variant, [dict(zip(grid, values)) for values in product(*grid.values())]


def _drop_missing_combinations(
        method: DismantlingMethod, candidates: List[Dict[str, ParameterValue]]
) -> List[Dict[str, ParameterValue]]:
    """Leave out what cannot be run, e.g. the models of a grid that were not trained.

    If nothing can be run, everything is kept: creating the variants raises the error.
    """
    existing = [parameters for parameters in candidates if method.tuned_combinations(parameters)]
    if not existing or len(existing) == len(candidates):
        return candidates

    missing = [format_key(method.key, parameters) for parameters in candidates if parameters not in existing]
    _logger.warning(f"These combinations cannot be run, and are skipped: {', '.join(missing)}")

    return existing


def select_variants(text: str) -> List[MethodVariant]:
    """Return the variants described by a text. See the module for the syntax.

    Raises:
        KeyError: If a method does not exist. The argument is its name.
        ValueError: If the text is not valid.
    """
    method_text, *reinsertion_texts = _REINSERTION_SEPARATOR.split(text)
    if len(reinsertion_texts) > 1:
        raise ValueError(f"More than one reinsertion in '{text}'")

    if method_text.partition(":")[0] in named_variants:
        named, candidates = _parse_named_variant(method_text)
        method, own_reinsertion = named.method, named.reinsertion
        if reinsertion_texts and own_reinsertion not in (None, method.reinsertion):
            raise ValueError(f"{named.alias} already has a reinsertion")
    else:
        method, candidates = _parse_method(method_text, dismantling_methods)
        own_reinsertion = method.reinsertion
    sources = [
        MethodVariant(method, parameters, own_reinsertion)
        for parameters in _drop_missing_combinations(method, candidates)
    ]

    if not reinsertion_texts:
        return [_named(source) for source in sources]

    if reinsertion_texts == [NO_REINSERTION]:
        reinsertions = [None]
    else:
        reinsertion, candidates = _parse_method(reinsertion_texts[0], reinsertion_methods)
        reinsertions = [ReinsertionVariant(reinsertion, parameters) for parameters in candidates]

    return [
        _named(MethodVariant(source.method, source.parameters, reinsertion))
        for source in sources
        for reinsertion in reinsertions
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
    """Return the variant to which a stored run belongs: the parameters to tune are ignored.

    Raises:
        KeyError: If the method is not registered, or its parameters have changed.
    """
    declared = dismantling_methods[method].parameters
    best_of = dismantling_methods[method].best_of
    parameters = {name: value for name, value in parameters.items() if name not in best_of}
    # Never assume the default value for a parameter that is not in the results
    if set(parameters) != set(declared) - set(best_of):
        raise KeyError(f"The parameters of {method} have changed")

    return find_variant(make_variant_key(method, parameters, reinsertion_key or NO_REINSERTION))


def all_variants() -> List[MethodVariant]:
    """Return the whole grid of all the methods, and the named variants that are not in it."""
    variants = [variant for key in dismantling_methods for variant in select_variants(key)]

    return list({variant.key: variant for variant in [*variants, *named_variants.values()]}.values())
