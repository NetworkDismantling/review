"""The pages of the website are assembled from the documentation and from what the methods declare."""
import re
import sys
from pathlib import Path

import pytest

from network_dismantling import dismantling_methods, reinsertion_methods
from network_dismantling.list_methods import accepted_values
from network_dismantling.registry import DismantlingMethod, Parameter

REPOSITORY = Path(__file__).resolve().parents[1]
# The scripts of the website are not part of the package
sys.path.insert(0, str(REPOSITORY / "website"))

from method_pages import citation_anchors, method_page  # noqa: E402

import build  # noqa: E402


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    folder = tmp_path_factory.mktemp("website")
    build.assemble(folder)

    return folder / "pages"


def test_every_method_has_its_page(pages):
    keys = {*dismantling_methods, *reinsertion_methods}

    assert {path.stem for path in (pages / "methods").glob("*.md")} == {*keys, "index"}
    index = (pages / "methods" / "index.md").read_text()
    assert all(f"({key}.md)" in index for key in keys)


def test_links_between_pages_exist(pages):
    for page in pages.rglob("*.md"):
        text = re.sub(r"```.*?```", "", page.read_text(), flags=re.DOTALL)
        for link in re.findall(r"\]\(([^)#\s]+)", text):
            assert link.startswith(("https://", "http://", "mailto:")) or (page.parent / link).is_file(), (page, link)


def test_links_are_converted():
    code = "\n```\n[e](usage.md)\n```\n"
    text = f"[a](usage.md#networks) [b](../src/core) [c](https://x.org/usage.md) [d](#here){code}"

    assert build.convert_links(text, "docs/architecture.md") == (
        f"[a](usage.md#networks) [b]({build.GITHUB}/tree/{build.BRANCH}/src/core) [c](https://x.org/usage.md) "
        f"[d](#here){code}"
    )
    assert build.convert_links("[a](docs/usage.md) [b](network_dismantling/GDM/README.md)", "README.md") == (
        "[a](docs/usage.md) [b](network_dismantling/GDM/index.md)"
    )
    with pytest.raises(FileNotFoundError, match="missing.md"):
        build.convert_links("[a](missing.md)", "README.md")


def test_citations_are_found_by_doi():
    anchors = citation_anchors("## Algorithms\n### Min-Sum (MS) & greedy\n> https://doi.org/10.1/x. \n"
                               "### B\n doi = {10.1000/ABC}, 10.1000/abc.\n### C\nhttps://doi.org/10.1000/abc\n")

    assert anchors == {"10.1000/abc": "b"}


def test_a_method_of_another_package_has_a_page():
    def function(network, depth, **kwargs):
        """Remove `nothing`.

        Details.
        """

    method = DismantlingMethod(function, "Mine", key="mine", name="My | method",
                               parameters={"depth": Parameter([1, 2], minimum=1)})
    page = method_page(method, {}, lambda path: None)

    assert page.startswith("# My | method\n\nRemove `nothing`.\n")
    assert "| `depth` | 1, 2 | int from 1 |" in page
    assert "## Citation" not in page and "Here:" not in page


@pytest.mark.parametrize("parameter, expected", [
    (Parameter([1], minimum=0, maximum=5), ["from 0", "to 5"]),
    (Parameter([0.5], minimum=5e-324, maximum=1 - 2 ** -53), ["over 0", "under 1"]),
    (Parameter([0.5], minimum=0.25), ["from 0.25"]),
    (Parameter(["a"], choices=["a", "b"]), ["one of: a, b"]),
])
def test_the_accepted_values_are_described(parameter, expected):
    assert accepted_values(parameter) == expected
