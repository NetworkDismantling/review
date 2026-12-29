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
"""How each method is drawn: always in the same way, whatever the other methods in the figure.

There are more methods than colors that can be told apart. A color is thus shared by similar methods, that
have different lines. Heuristics have muted colors, and are never solid. The marker is for the reinsertion, and
the way it is filled for its options.

The colors depend on the palette, while the lines and the methods that share a color do not.

This is the only file with the styles of the methods of this package. A method that is not here, e.g. from
another repository, gets a style that only depends on its name. It can suggest its color with ``plot_color``.
"""
import zlib
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Union

from network_dismantling.common.reinsertion import NO_REINSERTION


@dataclass(frozen=True)
class Palette:
    """Colors of a figure. The keys of ``colors`` are the names used by :data:`THEME`, the same in all the palettes."""

    colors: Mapping[str, str]
    background: str = "#ffffff"
    text: str = "#191919"


# From "black" onwards, muted colors for the heuristics.
#
# In "default" and "dark", any two methods can be told apart, also with protanopia, deuteranopia or tritanopia, and all
# the colors have a contrast of at least 3:1 with the background, as WCAG 2.1 asks for graphics. They were found with
# a numerical search of the largest distance between the closest two colors, one for each hue. The tests check it.
PALETTES: Mapping[str, Palette] = {
    "default": Palette({
        "blue": "#0f32cd",
        "orange": "#d27d32",
        "aqua": "#23a0b9",
        "yellow": "#6e6400",
        "magenta": "#780f64",
        "green": "#004b14",
        "violet": "#aa3cfa",
        "red": "#dc235f",
        "black": "#000000",
        "gray": "#949494",
        "brown": "#2e2e2e",
        "olive": "#757575",
        "steel": "#525252",
    }),
    # For slides with a dark background
    "dark": Palette({
        "blue": "#1955ff",
        "orange": "#f58c19",
        "aqua": "#14b9a5",
        "yellow": "#f5dc05",
        "magenta": "#aa3796",
        "green": "#19ffb9",
        "violet": "#aa87f5",
        "red": "#e10f0f",
        "black": "#ffffff",
        "gray": "#6a6a6a",
        "brown": "#d2d2d2",
        "olive": "#898989",
        "steel": "#adadad",
    }, background="#191919", text="#efefef"),
    # The colors of Okabe and Ito (https://jfly.uni-koeln.de/color/), often used for color vision deficiencies. A dark
    # violet and a dark red replace the light yellow, that is hard to see on white. Three colors have a low contrast
    "okabe-ito": Palette({
        "blue": "#0072b2",
        "orange": "#d55e00",
        "aqua": "#56b4e9",
        "yellow": "#e69f00",
        "magenta": "#cc79a7",
        "green": "#009e73",
        "violet": "#3c1078",
        "red": "#80101e",
        "black": "#000000",
        "gray": "#adadad",
        "brown": "#333333",
        "olive": "#858585",
        "steel": "#5c5c5c",
    }),
    # The default colors of Matplotlib. Not suitable for color vision deficiencies
    "tableau": Palette({
        "blue": "#1f77b4",
        "orange": "#ff7f0e",
        "aqua": "#17becf",
        "yellow": "#bcbd22",
        "magenta": "#e377c2",
        "green": "#2ca02c",
        "violet": "#9467bd",
        "red": "#d62728",
        "black": "#333333",
        "gray": "#9a9a9a",
        "brown": "#8c564b",
        "olive": "#6b6b1f",
        "steel": "#5b7083",
    }),
}
DEFAULT_PALETTE = "default"

# As in Matplotlib: the name of a style, or an offset and the length of each segment and space
Line = Union[str, Tuple[int, Tuple[float, ...]]]
LINES: Mapping[str, Line] = {
    "solid": "-",
    "dashed": (0, (5, 1.5)),
    "dotted": (0, (1, 1.2)),
}

# Color and line of the methods, or of the variants with some values of their parameters
THEME: Mapping[str, Tuple[str, str]] = {
    "GDM": ("blue", "solid"),
    "CoreGDM": ("blue", "dashed"),
    "GND": ("orange", "solid"),
    "EGND": ("orange", "dashed"),
    "CoreHD": ("aqua", "solid"),
    "ExplosiveImmunization:sigma=1": ("yellow", "solid"),
    "ExplosiveImmunization:sigma=2": ("yellow", "dashed"),
    "MS": ("green", "solid"),
    "MSR": ("green", "solid"),
    "vertex_entanglement": ("violet", "solid"),
    "domirank": ("violet", "dashed"),
    "CollectiveInfluence:l=1": ("red", "dotted"),
    "CollectiveInfluence:l=2": ("red", "solid"),
    "CollectiveInfluence:l=3": ("red", "dashed"),
    "network_entanglement:beta=0.01": ("magenta", "dotted"),
    "network_entanglement:beta=0.33": ("magenta", "dashed"),
    "network_entanglement:beta=0.9": ("magenta", "solid"),
    # Dotted if the scores are computed once, dashed if they are computed again after each removal
    "degree": ("black", "dotted"),
    "degree_dynamic": ("black", "dashed"),
    "betweenness_centrality": ("brown", "dotted"),
    "betweenness_centrality_dynamic": ("brown", "dashed"),
    "pagerank": ("steel", "dotted"),
    "pagerank_dynamic": ("steel", "dashed"),
    "eigenvector_centrality": ("olive", "dotted"),
    "eigenvector_centrality_dynamic": ("olive", "dashed"),
    "random": ("gray", "dotted"),
    "exact_search": ("black", "solid"),
}

NO_REINSERTION_MARKER = "s"
# The reinsertion is a step of the algorithm, as in Collective Influence
OWN_REINSERTION_MARKER = "P"
REINSERTION_MARKERS: Mapping[str, str] = {
    "smallest_component": "o",
    "fewest_components": "^",
    "smallest_lcc": "D",
}
# How the marker is filled, as in Matplotlib: solid, empty, or only a half
REINSERTION_FILLS: Mapping[Tuple[str, str], str] = {
    ("order=degree", "ties=index"): "full",
    ("order=degree", "ties=last_removed"): "none",
    ("order=original", "ties=index"): "left",
    ("order=original", "ties=last_removed"): "bottom",
}

# Only for what is not in the theme
_OTHER_MARKERS = ("v", "X", "*", "p", "<", ">")
_OTHER_COLORS = ("blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red")
_OTHER_LINES: Tuple[Line, ...] = (
    (0, (5, 1.5, 1, 1.5)),
    (0, (5, 1.5, 1, 1.5, 1, 1.5)),
    (0, (9, 1.5, 1, 1.5)),
    (0, (9, 1.5, 3, 1.5)),
)


@dataclass(frozen=True)
class PlotStyle:
    """Style of a curve, for Matplotlib."""

    color: str
    line: Line
    marker: str
    fill: str = "full"


def _choose(options: tuple, text: str):
    # Not `hash`, that changes at every execution
    return options[zlib.crc32(text.encode()) % len(options)]


def plot_style(key: str,
               own_reinsertion: bool = False,
               color_hint: Optional[str] = None,
               palette: str = DEFAULT_PALETTE,
               ) -> PlotStyle:
    """Return the style of a variant.

    Args:
        key: Text that identifies the variant, as in the results.
        own_reinsertion: Whether a reinsertion is a step of the algorithm. If the key has another one, that is shown.
        color_hint: Color suggested by the method. The theme has the precedence.
        palette: Name of one of the :data:`PALETTES`.

    Raises:
        KeyError: If the palette does not exist.
    """
    colors = PALETTES[palette].colors
    variant, _, reinsertion = key.partition("+")
    method, *parameters = variant.split(":")
    fill = "full"
    reinsertion, *options = reinsertion.split(":")
    if reinsertion in ("", NO_REINSERTION):
        marker = OWN_REINSERTION_MARKER if own_reinsertion else NO_REINSERTION_MARKER
    else:
        marker = REINSERTION_MARKERS.get(reinsertion) or _choose(_OTHER_MARKERS, reinsertion)
        fill = next((fill for values, fill in REINSERTION_FILLS.items() if set(values) <= set(options)), fill)

    same_method = [entry for entry in THEME if entry.split(":")[0] == method]
    matching = [entry for entry in same_method if set(entry.split(":")[1:]) <= set(parameters)]
    if matching:
        color, line = THEME[max(matching, key=len)]  # The most specific
        return PlotStyle(colors[color], LINES[line], marker, fill)

    if same_method:
        # Other values of the parameters: same color, but another line
        color = colors[THEME[same_method[0]][0]]
        line = _choose(_OTHER_LINES, variant)
    else:
        color = color_hint or colors[_choose(_OTHER_COLORS, method)]
        line = "-" if color_hint and not parameters else _choose(_OTHER_LINES, variant)

    return PlotStyle(color, line, marker, fill)
