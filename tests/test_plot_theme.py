"""The style of a method is always the same, and different from those of the others."""
import pytest

from network_dismantling.plot_theme import DEFAULT_PALETTE, LINES, PALETTES, THEME, plot_style
from network_dismantling.registry import dismantling_methods, find_variant, select_variants


def style_of(name):
    variant = find_variant(name)
    return plot_style(variant.key, variant.includes_reinsertion, variant.plot_color)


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
    a, b = (plot_style("GND+smallest_lcc", palette=palette) for palette in ("default", "colorblind"))

    assert a.color != b.color
    assert (a.line, a.marker) == (b.line, b.marker)


@pytest.mark.parametrize("without, with_reinsertion", [
    ("GND", "GNDR"),
    ("MS", "MSR"),
    ("network_entanglement_mid", "network_entanglement_mid_reinsertion"),
    ("degree", "degree+smallest_lcc:ties=index:order=degree"),
])
def test_a_reinsertion_only_changes_the_marker(without, with_reinsertion):
    a, b = style_of(without), style_of(with_reinsertion)

    assert (a.color, a.line) == (b.color, b.line)
    assert (a.marker, b.marker) == ("s", "o")


def test_other_values_of_the_parameters_keep_the_color():
    known, other = style_of("CollectiveInfluence:l=2"), style_of("CollectiveInfluence:l=7")

    assert other.color == known.color
    assert other.line not in [style_of(f"CollectiveInfluence:l={l}").line for l in (1, 2, 3)]


def test_methods_that_are_not_in_the_theme():
    style = plot_style("new_method:depth=2")

    # Fixed: it must not depend on the execution, nor on the other methods
    assert style == plot_style("new_method:depth=2")
    assert (style.color, style.marker) == ("#00b894", "s")
    assert style.line not in LINES.values()
    assert plot_style("new_method:depth=2+smallest_lcc").marker == "o"
    assert plot_style("new_method", color_hint="red").color == "red"
    assert plot_style("GND", color_hint="red") == plot_style("GND")
