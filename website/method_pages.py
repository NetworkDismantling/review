"""Pages of the methods, written from what they declare: a method that is registered has its page."""
import inspect
import re
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from network_dismantling.list_methods import accepted_values, join_values
from network_dismantling.registry import DismantlingMethod, ReinsertionMethod
from network_dismantling.utils.compare_originals import find_original, why_approximate

Method = DismantlingMethod | ReinsertionMethod

_DOI = re.compile(r"10\.\d{4,}/[^\s,;}\])>\"]+")


def _dois(text: str) -> List[str]:
    return [doi.rstrip(".").lower() for doi in _DOI.findall(text)]


def citation_anchors(citations: str) -> Dict[str, str]:
    """Return the anchor of the section of CITATIONS.md where each DOI is found first.

    Args:
        citations: Text of the file.
    """
    anchors: Dict[str, str] = {}
    anchor = ""
    for line in citations.splitlines():
        if heading := re.match(r"#{2,4} (.+)", line):
            # As GitHub does
            anchor = re.sub(r"[^\w\- ]", "", heading[1].strip().lower()).replace(" ", "-")
        for doi in _dois(line):
            anchors.setdefault(doi, anchor)

    return anchors


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    lines = [header, ["---"] * len(header), *rows]

    return ["| " + " | ".join(cell.replace("|", "\\|") for cell in line) + " |" for line in lines]


def _plain(name: str) -> str:
    """Return a name without the LaTeX that some have for the plots."""
    return re.sub(r"\$\\mathrm\{(.+?)\}\$", r"\1", name)


def description(method: Method) -> str:
    """Return the first sentences about a method: those declared, or the first paragraph of its function."""
    text = method.description or inspect.unwrap(method.function).__doc__ or ""

    return inspect.cleandoc(text).split("\n\n")[0].replace("\n", " ").replace("``", "`").strip()


def _parameters(method: Method) -> List[str]:
    if not method.parameters:
        return []
    rows = [
        [f"`{name}`", join_values(parameter.values), " ".join([parameter.type.__name__, *accepted_values(parameter)])]
        for name, parameter in method.parameters.items()
    ]
    lines = ["## Parameters", "", *_table(["Name", "Default values", "Accepted"], rows), ""]
    tuned = getattr(method, "best_of", ())
    if tuned:
        lines += [f"The result on each network is the best run over the values of: "
                  f"{', '.join(f'`{name}`' for name in tuned)}. All of them are stored.", ""]
    elif any(len(parameter.values) > 1 for parameter in method.parameters.values()):
        lines += ["If no value is chosen, there is a run for each combination of the default ones.", ""]

    return lines


def _reinsertion(method: DismantlingMethod) -> List[str]:
    if method.reinsertion is not None:
        text = (f"The method includes a reinsertion, `{method.reinsertion.key}`. "
                f"`{method.key}+none` is the method without it.")
    elif method.includes_reinsertion:
        text = "The method includes the reinsertion of its authors, that cannot be separated."
    else:
        text = f"The method has none of its own. Any can be added, e.g. `{method.key}+smallest_component`."

    return ["## Reinsertion", "", text, ""]


def _origin(method: Method, link: Callable[[Path], Optional[str]]) -> List[str]:
    lines = ["## Code", ""]
    interface = Path(inspect.getfile(inspect.unwrap(method.function))).resolve()
    if url := link(interface):
        lines.append(f"- Here: [{interface.parent.name}]({url.rpartition('/')[0].replace('/blob/', '/tree/')})")
    if method.source:
        lines.append(f"- Source: <{method.source}>")
    if method.license_file:
        url = link(Path(method.license_file).resolve())
        lines.append(f"- License: [the one of its authors]({url})" if url else "- License: that of its authors")
    lines.append("")

    if isinstance(method, DismantlingMethod) and find_original(method) is not None:
        reason = why_approximate(method)
        lines += [
            "The program of the authors is in the repository too, and the two can be compared:" if reason is None else
            f"The program of the authors is in the repository too, but the removals may be different: {reason}.",
            "", "```bash", f"ndbench compare -m {method.key} --random 100", "```", "",
        ]

    return lines


def method_page(method: Method, anchors: Mapping[str, str], link: Callable[[Path], Optional[str]]) -> str:
    """Return the page of a method, in Markdown.

    Args:
        method: The method.
        anchors: Output of :func:`citation_anchors`.
        link: It returns the address of a file, or None if it is not in this repository.
    """
    dismantling = isinstance(method, DismantlingMethod)
    text = method.key if dismantling else f"GND+{method.key}"
    lines = [f"# {_plain(method.name)}", "", description(method), "", "```bash",
             f"ndbench run -m {text} -l dataset/test_review -F corruption -t 0.1", "```", ""]
    if dismantling:
        if method.required_imports:
            lines += [f"It needs {', '.join(f'`{name}`' for name in method.required_imports)}: use the environment "
                      f"`gdl`, with `pixi run -e gdl`.", ""]
        if method.max_nodes is not None:
            lines += [f"It only runs on networks with up to {method.max_nodes} nodes.", ""]
    lines += _parameters(method)
    if dismantling:
        if method.variants:
            rows = [[f"`{variant.alias}`", _plain(variant.name), f"`{variant.key}`"] for variant in method.variants]
            lines += ["## Names", "", *_table(["Name", "Meaning", "The same as"], rows), ""]
        lines += _reinsertion(method)
    lines += _origin(method, link)
    if method.citation:
        lines += ["## Citation", "", *(f"> {line}" for line in method.citation.strip().splitlines()), ""]
        anchor = next((anchors[doi] for doi in _dois(method.citation) if doi in anchors), None)
        if anchor:
            lines += [f"The BibTeX entry is in the [citations](../CITATIONS.md#{anchor}).", ""]

    return "\n".join(lines)


def index_page(dismantling: Sequence[DismantlingMethod], reinsertion: Sequence[ReinsertionMethod]) -> str:
    """Return the page with the list of the methods."""

    def rows(methods: Sequence[Method]) -> List[List[str]]:
        return [[f"[{_plain(method.name)}]({method.key}.md)", f"`{method.key}`", description(method)]
                for method in methods]

    header = ["Method", "Name in `ndbench`", "Description"]

    return "\n".join([
        "# Methods", "",
        "These pages are written from what the methods declare. `ndbench methods` shows the same on the command line.",
        "",
        "## Dismantling", "", *_table(header, rows(dismantling)), "",
        "## Reinsertion", "",
        "A reinsertion follows a method, and puts back the nodes that did not have to be removed. See the "
        "[usage](../docs/usage.md#reinsertion).", "", *_table(header, rows(reinsertion)), "",
    ])
