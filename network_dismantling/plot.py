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

"""Plot the size of the LCC after each removal, one figure for each network.

For each method there is only the best run, according to the metric.
"""
import logging
from operator import itemgetter
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator

from network_dismantling.common.cli_arguments import (
    add_results_arguments,
    add_verbosity_argument,
    make_parser,
    positive_int,
    setup_logging,
)
from network_dismantling.common.storage.run_frame import check_threshold, read_run_frame
from network_dismantling.plot_theme import DEFAULT_PALETTE, PALETTES, plot_style
from network_dismantling.registry import MethodVariant, find_variant

logger = logging.getLogger(__name__)

# With more, the names would cover the curves
MAX_LABELED_CURVES = 6

column_duplicates = [
    "network",
    "heuristic",
    # "removals",
]

replace_labels = {
    "Machine Learning": "GDM",
    "Machine Learning +R": "GDM +R",
    "Machine Learning + R": "GDM +R",
    "Gndr": "GND +R",
    "Gnd": "GND",
    "Ms": "MS",
    "Msr": "MS +R",
    "Corehd": "CoreHD",
    "Egnd": "EGND",
    "Ei S1": r"EI $\sigma_1$",
    "Ei S2": r"EI $\sigma_2$",

    "Collectiveinfluencel1": r"CI $\ell-1$",
    "Collectiveinfluencel2": r"CI $\ell-2$",
    "Collectiveinfluencel3": r"CI $\ell-3$",

    "Gdm": "GDM",
    "Gdm +R": "GDM +R",
    "Coregdm": "CoreGDM",
    "Coregdm +R": "CoreGDM +R",
    "Finder Nd": "FINDER",

    "Pagerank": "PR",
    "Betweenness Centrality": "BC",
    "Degree": "D",

    "Degree (dynamic)": "AD",
}

rename_networks = {
    "moreno_blogs_blogs": "moreno_blogs",
    "moreno_health_health": "moreno_health",
    "moreno_train_train": "moreno_train",
    "subelj_cora_cora": "subelj_cora",
    "subelj_jdk_jdk": "subelj_jdk",
    "subelj_jung-j_jung-j": "subelj_jung-j",
}

# The networks of the review. A query can use them: network in @review_networks
review_networks = [
    "arenas-meta",
    "dimacs10-celegansneural",
    "foodweb-baydry",
    "foodweb-baywet",
    "maayan-figeys",
    "maayan-foodweb",
    "maayan-Stelzl",
    "maayan-vidal",
    "moreno_propro",
    "cfinder-google",
    "cit-HepPh",
    "citeseer",
    "com-amazon",
    "com-dblp",
    "dblp-cite",
    "dimacs10-polblogs",
    "econ-wm1",
    "linux",
    "p2p-Gnutella06",
    "p2p-Gnutella31",
    "subelj_jdk_jdk",
    "subelj_jung-j_jung-j",
    "web-EPA",
    "web-NotreDame",
    "web-Stanford",
    "web-webbase-2001",
    "wordnet-words",
    "advogato",
    "com-youtube",
    "corruption",
    "digg-friends",
    "douban",
    "ego-twitter",
    "email-EuAll",
    "hyves",
    "librec-ciaodvd-trust",
    "librec-filmtrust-trust",
    "loc-brightkite",
    "loc-gowalla",
    "moreno_crime_projected",
    "moreno_train_train",
    "munmun_digg_reply_LCC",
    "munmun_twitter_social",
    "opsahl-ucsocial",
    "pajek-erdos",
    "petster-cat-household",
    "petster-catdog-household",
    "petster-hamster",
    "slashdot-threads",
    "slashdot-zoo",
    "soc-Epinions1",
    "twitter_LCC",
    "ARK201012_LCC",
    "dimacs9-COL",
    "dimacs9-NY",
    "eu-powergrid",
    "gridkit-eupowergrid",
    "gridkit-north_america",
    "inf-USAir97",
    "internet-topology",
    "london_transport_multiplex_aggr",
    "opsahl-openflights",
    "opsahl-powergrid",
    "oregon2_010526",
    "power-eris1176",
    "roads-california",
    "roads-northamerica",
    "roads-sanfrancisco",
    "route-views",
    "tech-RL-caida",
]


def select_runs(df: pd.DataFrame, query: Optional[str]) -> pd.DataFrame:
    """Return the runs to compare, with one more metric.

    It is ``average_dmg``, the fraction of the network outside the LCC, for each removal up to the peak of
    the SLCC.

    Args:
        df: Output of :func:`~network_dismantling.common.storage.run_frame.read_run_frame`.
        query: Which runs, see :meth:`pandas.DataFrame.query`. By default, all.

    Raises:
        ValueError: If the query is not valid, or the runs have different thresholds, or there are none.
    """
    df = df.assign(average_dmg=(1 - df["lcc_size_at_peak"] / df["network_size"]) / df["slcc_peak_at"])
    if query is not None:
        try:
            df = df.query(query)
        except (NameError, SyntaxError, TypeError) as e:
            raise ValueError(f"The query '{query}' is not valid: {e}") from None
    if df.empty:
        raise ValueError("No results match the query")
    check_threshold(df)

    return df


def best_runs(df: pd.DataFrame, metric: str, descending: bool = False) -> pd.DataFrame:
    """Return the best run of each method on each network, from the best method.

    Args:
        df: Output of :func:`select_runs`.
        metric: Column to compare.
        descending: Whether the highest value is the best.
    """
    # If the metric is the same for two runs, compare another one
    sort_by = [metric, *{"r_auc": ["rem_num"], "rem_num": ["r_auc"]}.get(metric, [])]

    return df.sort_values(by=sort_by, ascending=not descending).drop_duplicates(subset=column_duplicates, keep="first")


def _find_variant(heuristic: str) -> MethodVariant | None:
    try:
        return find_variant(heuristic)
    except KeyError:
        # E.g. PyTorch is missing, or the method was renamed
        return None


def get_short_name(heuristic: str) -> str:
    variant = _find_variant(heuristic)

    return heuristic if variant is None else variant.short_name


def _label_curves(ax: plt.Axes) -> None:
    """Write the name of each curve next to it, so that the figure can be read without telling the colors apart.

    A name is left out, and is only in the legend, if there is no room for it.
    """
    ax.figure.canvas.draw()  # Sets the final size of the axes
    lines = ax.get_lines()
    steps = np.linspace(0, 1, 400)
    # Points at the same distance along each curve, in pixels
    curves = []
    for line in lines:
        points = ax.transData.transform(line.get_xydata())
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
        length /= max(length[-1], 1)
        curves.append(np.column_stack([np.interp(steps, length, column) for column in points.T]))

    pixels = ax.figure.dpi / 72
    margin = 2 * pixels
    axes_box = ax.get_window_extent()
    used = []
    for i, (line, curve) in enumerate(zip(lines, curves)):
        text = ax.annotate(line.get_label(), (0, 0), xytext=(0, 0),
                           xycoords="figure pixels", textcoords="offset points",
                           ha="center", va="center", fontsize="small",
                           arrowprops={"arrowstyle": "-", "color": line.get_color(), "shrinkA": 0, "shrinkB": 0})
        size = text.get_window_extent()
        half = np.array([size.width, size.height]) / 2 + margin
        others = np.concatenate([other for j, other in enumerate(curves) if j != i] or [np.empty((0, 2))])

        best = None
        for point in curve[20:-20:10]:
            # Far from the other curves, where the line that joins the name can only be of this one
            clearance = min(np.hypot(*(others - point).T).min(initial=np.inf), 40 * pixels)
            for direction in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
                for distance in (8, 16, 28):
                    center = point + direction * (half + distance * pixels / 2)
                    low, high = center - half, center + half
                    if (low < axes_box.min).any() or (high > axes_box.max).any():
                        continue
                    if any((low < b).all() and (high > a).all() for a, b in used):
                        continue
                    if ((np.concatenate(curves) > low) & (np.concatenate(curves) < high)).all(axis=1).any():
                        continue
                    score = clearance - distance * pixels
                    if best is None or score > best[0]:
                        best = score, point, center

        if best is None:
            text.remove()
            continue
        _, point, center = best
        used.append((center - half, center + half))
        # In the units of the data, or it would move when the figure is saved
        text.xy, text.xycoords = ax.transData.inverted().transform(point), "data"
        text.set_position((center - point) / pixels)


def plot_networks(df: pd.DataFrame, output: Path, show_first: int, context: str,
                  palette: str = DEFAULT_PALETTE) -> None:
    """Save a figure for each network.

    Args:
        df: Output of :func:`best_runs`.
        output: Directory of the figures.
        show_first: How many methods to plot, from the best.
        context: Size of the elements, see :func:`seaborn.set_theme`.
        palette: Colors of the methods and of the background, see :mod:`~network_dismantling.plot_theme`.
    """
    background, text = PALETTES[palette].background, PALETTES[palette].text
    sns.set_theme(context=context, style="ticks", font="sans-serif", rc={
        "figure.facecolor": background,
        "axes.facecolor": background,
        **dict.fromkeys(["text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color"], text),
    })
    output.mkdir(parents=True, exist_ok=True)

    for network_name, group_df in df.groupby("network"):
        num_runs = group_df.shape[0]
        group_df = group_df.head(show_first)

        summary = group_df[["heuristic", "rem_num", "r_auc", "average_dmg"]].to_string(index=False)
        logger.info(f"Network {network_name}, showing first {len(group_df)}/{num_runs} runs:\n{summary}\n")

        max_num_removals = 0
        styles = {}

        groups = group_df.groupby("heuristic", sort=True)

        # Create new figure
        fig, ax = plt.subplots()

        for function_name, heuristic_df in groups:
            variant = _find_variant(function_name)
            heuristic_name = get_short_name(function_name)

            if heuristic_df.shape[0] > 1:
                raise RuntimeError(f"There should be only one row per heuristic. "
                                   f"Found {heuristic_df.shape[0]} for {heuristic_name} in network {network_name}"
                                   )

            removals = heuristic_df["removals"].iloc[0]

            num_removals = len(removals)
            max_num_removals = max(max_num_removals, num_removals)

            if variant is None:
                style = plot_style(function_name, palette=palette)
            else:
                style = plot_style(variant.key, variant.method.includes_reinsertion, variant.plot_color, palette)

            if style in styles:
                logger.warning(f"{heuristic_name} and {styles[style]} are drawn in the same way")
            styles[style] = heuristic_name

            # TODO Improve this
            x = list(map(itemgetter("removal_num"), removals))
            y = list(map(itemgetter("lcc_size"), removals))

            plt.plot(x, y,
                     linestyle=style.line,
                     marker=style.marker,
                     # One for each removal would cover the line
                     markevery=0.08,
                     markersize=5,
                     fillstyle="full" if style.fill == "none" else style.fill,
                     # The line must not be seen through the empty part
                     markerfacecolor=background if style.fill == "none" else style.color,
                     markerfacecoloralt=background,
                     markeredgecolor=style.color,
                     linewidth=2,
                     color=style.color,
                     label=str(heuristic_name)
                     )

        fig.gca().set_xbound(lower=1)

        fig.gca().xaxis.set_major_locator(MaxNLocator(integer=True))

        # Add labels
        plt.xlabel('Number of removed nodes')
        plt.ylabel('LCC Size')

        # Rotate xticks
        plt.xticks(rotation=30)

        # Despine the plot
        sns.despine()

        plt.legend(title="Method",
                   bbox_to_anchor=(1.05, 0.5),
                   loc="center left",
                   borderaxespad=0.,
                   frameon=False,
                   # Long enough to recognize the type of line
                   handlelength=4,
                   )

        plt.xlim(right=max_num_removals * 1.05)
        if len(styles) <= MAX_LABELED_CURVES:
            _label_curves(ax)
        plt.savefig(output / f"{network_name}.pdf", bbox_inches='tight')
        plt.close('all')


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = make_parser(__doc__, prog)
    add_results_arguments(parser)
    parser.add_argument("-o", "--output", type=Path, required=True, metavar="DIR", help="Directory of the figures")
    parser.add_argument("--show-first", type=positive_int, default=15, metavar="N",
                        help="Plot only the best N methods for each network (default: %(default)s)")
    parser.add_argument("--context", default="paper", choices=["paper", "talk", "poster"],
                        help="Size of the text and of the lines (default: %(default)s)")
    parser.add_argument("--palette", default=DEFAULT_PALETTE, choices=list(PALETTES),
                        help="Colors of the figures (default: %(default)s)")
    add_verbosity_argument(parser)
    args = parser.parse_args(argv)
    setup_logging(args.verbosity)
    if args.output.is_file():
        parser.error(f"{args.output} is not a directory")

    try:
        df = select_runs(read_run_frame(args.results, include_removals=True), args.query)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    plot_networks(best_runs(df, args.metric, args.descending), args.output, args.show_first, args.context,
                  args.palette)


if __name__ == "__main__":
    main()
