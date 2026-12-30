"""Build the website of the documentation.

    pixi run docs            # In build/website/site
    pixi run docs --serve    # Also show it on this computer

The pages are the Markdown files of the repository, at the same relative paths, so that they are also read on GitHub.
Links to files that are not pages go to the repository. The pages of the methods come from what they declare.
"""
import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from posixpath import normpath, relpath
from typing import Dict, List, Optional, Sequence

from method_pages import Method, citation_anchors, index_page, method_page

from network_dismantling import dismantling_methods, reinsertion_methods, unavailable_modules

logger = logging.getLogger(__name__)

WEBSITE = Path(__file__).resolve().parent
REPOSITORY = WEBSITE.parent
OUTPUT = REPOSITORY / "build" / "website"
GITHUB = "https://github.com/NetworkDismantling/review"
BRANCH = "v2"

# Files of the repository, with the path of their page
PAGES = {
    "README.md": "index.md",
    "docs/usage.md": "docs/usage.md",
    "docs/adding-a-method.md": "docs/adding-a-method.md",
    "docs/architecture.md": "docs/architecture.md",
    "dataset/README.md": "dataset/index.md",
    "network_dismantling/GDM/README.md": "network_dismantling/GDM/index.md",
    "CHANGES.md": "CHANGES.md",
    "CITATIONS.md": "CITATIONS.md",
    "CONTRIBUTING.md": "CONTRIBUTING.md",
}
_LINK = re.compile(r"(?<=\]\()(?!https?:|mailto:|#)([^)#\s]+)(#[^)\s]*)?(?=\))")


def repository_url(path: Path) -> Optional[str]:
    """Return the address of a file or folder on GitHub, or None if it is not in this repository."""
    if not path.is_relative_to(REPOSITORY):
        return None

    return f"{GITHUB}/{'tree' if path.is_dir() else 'blob'}/{BRANCH}/{path.relative_to(REPOSITORY).as_posix()}"


def convert_links(text: str, source: str) -> str:
    """Make the relative links of a file of the repository work in its page.

    Args:
        text: Content of the file.
        source: Its path in the repository, one of :data:`PAGES`.

    Raises:
        FileNotFoundError: If a link is broken.
    """
    page_folder = PurePosixPath(PAGES[source]).parent.as_posix()

    def convert(match: re.Match) -> str:
        target = normpath(PurePosixPath(source).parent / match[1])
        if target in PAGES:
            return relpath(PAGES[target], page_folder) + (match[2] or "")
        if not (REPOSITORY / target).exists():
            raise FileNotFoundError(f"{source} has a link to {match[1]}, that does not exist")
        return repository_url(REPOSITORY / target) + (match[2] or "")

    # What is between ``` is code
    parts = re.split(r"(^ *```.*?^ *```)", text, flags=re.DOTALL | re.MULTILINE)

    return "".join(part if i % 2 else _LINK.sub(convert, part) for i, part in enumerate(parts))


def navigation(dismantling: Sequence[Method], reinsertion: Sequence[Method]) -> List[Dict]:
    """Return the menu of the website."""
    def pages(methods: Sequence[Method]) -> List[Dict]:
        return [{method.name.replace("$", ""): f"methods/{method.key}.md"} for method in methods]

    return [
        {"Start": "index.md"},
        {"Usage": "docs/usage.md"},
        {"Methods": ["methods/index.md", {"Dismantling": pages(dismantling)}, {"Reinsertion": pages(reinsertion)},
                     {"Train GDM": "network_dismantling/GDM/index.md"}]},
        {"Networks": "dataset/index.md"},
        {"Develop": [{"Adding a method": "docs/adding-a-method.md"}, {"Python interface": "python.md"},
                     {"Architecture": "docs/architecture.md"}, {"Contributing": "CONTRIBUTING.md"}]},
        {"Changes": "CHANGES.md"},
        {"Citations": "CITATIONS.md"},
    ]


def _to_toml(value: str | List | Dict) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{json.dumps(key)} = {_to_toml(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_to_toml, value)) + "]"

    return json.dumps(value)


def assemble(output: Path = OUTPUT) -> None:
    """Write the sources of the website in a folder, that is emptied first.

    Raises:
        FileNotFoundError: If a page has a link to a file that does not exist.
        RuntimeError: If the module of a method cannot be imported.
    """
    def by_name(methods: Dict[str, Method]) -> List[Method]:
        return sorted(methods.values(), key=lambda method: method.name.lower())

    if unavailable_modules:
        raise RuntimeError(f"Some methods would have no page: {unavailable_modules}")
    dismantling, reinsertion = by_name(dismantling_methods), by_name(reinsertion_methods)
    anchors = citation_anchors((REPOSITORY / "CITATIONS.md").read_text())

    contents = {page: convert_links((REPOSITORY / source).read_text(), source) for source, page in PAGES.items()}
    contents["python.md"] = (WEBSITE / "python.md").read_text()
    contents["methods/index.md"] = index_page(dismantling, reinsertion)
    for method in (*dismantling, *reinsertion):
        contents[f"methods/{method.key}.md"] = method_page(method, anchors, repository_url)

    shutil.rmtree(output, ignore_errors=True)
    for page, text in contents.items():
        path = output / "pages" / page
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    shutil.copy(WEBSITE / "style.css", output / "pages")
    shutil.copy(WEBSITE / "docstring_roles.py", output)
    configuration = (WEBSITE / "zensical.toml").read_text()
    menu = f"nav = {_to_toml(navigation(dismantling, reinsertion))}"
    (output / "zensical.toml").write_text(configuration.replace("nav = []", menu))
    logger.info(f"{len(contents)} pages in {output}")


def main(arguments: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serve", action="store_true", help="show the website on this computer")
    args = parser.parse_args(arguments)
    logging.basicConfig(format="%(message)s", level=logging.INFO)

    assemble()
    program = [sys.executable, "-m", "zensical"]
    subprocess.run([*program, "build", "--strict"], cwd=OUTPUT, check=True)
    if args.serve:
        subprocess.run([*program, "serve"], cwd=OUTPUT, check=True)


if __name__ == "__main__":
    main()
