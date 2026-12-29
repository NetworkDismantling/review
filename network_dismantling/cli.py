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
"""Benchmark of network dismantling methods."""
import argparse
import sys
from importlib import import_module
from typing import Optional, Sequence

# Module and description of each command. A module is imported only if its command is called
COMMANDS = {
    "run": ("network_dismantling.dismantler", "dismantle networks and store the results"),
    "methods": ("network_dismantling.list_methods", "list the methods and their parameters"),
    "plot": ("network_dismantling.plot", "plot the dismantling curves of each network"),
    "table": ("network_dismantling.table_output", "compare the methods in a table"),
    "best": ("network_dismantling.best_known", "keep the best results known for each network, and check them"),
    "convert": ("network_dismantling.converter", "convert networks to another format"),
    "import": ("network_dismantling.utils.import_results", "import the results of the previous versions"),
    "compare": ("network_dismantling.utils.compare_originals", "compare the methods with the code of their authors"),
}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Call the command given by the first argument, with the others."""
    argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(
        prog="ndbench",
        description=__doc__,
        epilog="commands:\n" + "\n".join(f"  {name:<10}{text}" for name, (_, text) in COMMANDS.items())
               + "\n\n'ndbench COMMAND -h' describes its arguments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, metavar="COMMAND")
    command = parser.parse_args(argv[:1]).command

    import_module(COMMANDS[command][0]).main(argv[1:], prog=f"{parser.prog} {command}")


if __name__ == "__main__":
    main()
