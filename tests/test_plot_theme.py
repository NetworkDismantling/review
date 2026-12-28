"""The style of a method is always the same, and different from those of the others."""
from itertools import combinations, product

import numpy as np
import pytest
from matplotlib.colors import to_rgb

from network_dismantling.plot_theme import DEFAULT_PALETTE, LINES, OWN_REINSERTION_MARKER, PALETTES, THEME, plot_style
from network_dismantling.registry import dismantling_methods, find_variant, reinsertion_methods, select_variants

METHOD_COLORS = ["blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"]
# Machado, Oliveira and Fernandes (2009), https://doi.org/10.1109/TVCG.2009.113, with severity 1
VISION = {
    "normal": np.eye(3),
    "protanopia": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ]),
    "deuteranopia": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ]),
    "tritanopia": np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ]),
}


def style_of(name):
    variant = find_variant(name)
    return plot_style(variant.key, variant.method.includes_reinsertion, variant.plot_color)


def test_the_theme_only_has_existing_methods_and_values():
    for entry in THEME:
        method = entry.split(":")[0]
        # Methods whose packages are missing are registered, but cannot be run
        assert method in dismantling_methods
        assert select_variants(entry)


@pytest.mark.parametrize("palette", PALETTES)
def test_no_two_methods_are_drawn_in_the_same_way(palette):
    # MSR is MS with its reinsertion: only the marker is different
    styles = [plot_style(entry, palette=palette) for entry in THEME if entry != "MSR"]

    assert len({(style.color, style.line) for style in styles}) == len(styles)


@pytest.mark.parametrize("palette", PALETTES)
def test_all_the_palettes_have_the_same_names(palette):
    colors = PALETTES[palette].colors

    assert set(colors) == set(PALETTES[DEFAULT_PALETTE].colors)
    assert len(set(colors.values())) == len(colors)
    assert {color for color, _ in THEME.values()} <= set(colors)


def test_a_palette_only_changes_the_colors():
    a, b = (plot_style("GND+smallest_lcc", palette=palette) for palette in ("default", "dark"))

    assert a.color != b.color
    assert (a.line, a.marker) == (b.line, b.marker)


@pytest.mark.parametrize("without, with_reinsertion", [
    ("GND", "GNDR"),
    ("network_entanglement_mid", "network_entanglement_mid_reinsertion"),
    ("degree", "degree+smallest_component:ties=index:order=degree"),
])
def test_a_reinsertion_only_changes_the_marker(without, with_reinsertion):
    a, b = style_of(without), style_of(with_reinsertion)

    assert (a.color, a.line) == (b.color, b.line)
    assert (a.marker, b.marker) == ("s", "o")


def test_each_reinsertion_has_its_marker():
    options = [f"ties={ties}:order={order}"
               for ties, order in product(["index", "last_removed"], ["degree", "original"])]
    names = ["GND", *(f"GND+{key}:{option}" for key in reinsertion_methods for option in options)]
    styles = [style_of(name) for name in names]

    assert len({(style.marker, style.fill) for style in styles}) == len(names)
    assert style_of("CollectiveInfluence:l=1").marker == style_of("MSR").marker == OWN_REINSERTION_MARKER
    # If there is also another one, it is more important
    assert style_of("CollectiveInfluence:l=1+smallest_lcc:ties=index:order=degree").marker == "D"


def _lab(color, vision):
    """Color in the space OKLab, where distances are similar to those that are perceived, for some type of vision."""
    rgb = np.array(to_rgb(color))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    linear = np.clip(VISION[vision] @ linear, 0, 1)
    cones = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                      [0.2119034982, 0.6806995451, 0.1073969566],
                      [0.0883024619, 0.2817188376, 0.6299787005]]) @ linear

    return np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                     [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ np.cbrt(cones)


def _contrast(a, b):
    """Contrast of WCAG 2.1, from 1 to 21."""
    luminances = []
    for color in (a, b):
        rgb = np.array(to_rgb(color))
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminances.append(linear @ [0.2126, 0.7152, 0.0722])

    return (max(luminances) + 0.05) / (min(luminances) + 0.05)


@pytest.mark.parametrize("palette", ["default", "dark"])
def test_the_colors_are_accessible(palette):
    colors, background = PALETTES[palette].colors, PALETTES[palette].background

    assert min(_contrast(color, background) for color in colors.values()) >= 3
    for vision, minimum in [("normal", 0.15), ("protanopia", 0.10), ("deuteranopia", 0.10), ("tritanopia", 0.10)]:
        for a, b in combinations(METHOD_COLORS, 2):
            distance = np.linalg.norm(_lab(colors[a], vision) - _lab(colors[b], vision))
            assert distance >= minimum, f"{a} and {b} are too similar with {vision}: {distance:.3f}"


def test_other_values_of_the_parameters_keep_the_color():
    known, other = style_of("CollectiveInfluence:l=2"), style_of("CollectiveInfluence:l=7")

    assert other.color == known.color
    assert other.line not in [style_of(f"CollectiveInfluence:l={l}").line for l in (1, 2, 3)]


def test_methods_that_are_not_in_the_theme():
    style = plot_style("new_method:depth=2")

    # Fixed: it must not depend on the execution, nor on the other methods
    assert style == plot_style("new_method:depth=2")
    assert (style.color, style.marker) == (PALETTES[DEFAULT_PALETTE].colors["aqua"], "s")
    assert style.line not in LINES.values()
    assert plot_style("new_method:depth=2+smallest_lcc").marker == "D"
    assert plot_style("new_method", color_hint="red").color == "red"
    assert plot_style("GND", color_hint="red") == plot_style("GND")
