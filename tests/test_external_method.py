"""A method in another package: it is compiled and installed on its own, and then found like the others."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "external_method"

# A path, whose nodes 2, 3 and 4 are removed. The reinsertion puts 3 back
SCRIPT = """
from graph_tool import Graph
from network_dismantling.common.removal import removal_node_ids
from network_dismantling.registry import find_variant

network = Graph([(node, node + 1) for node in range(8)], directed=False)
network.vertex_properties["static_id"] = network.new_vertex_property("int", vals=range(9))
run = find_variant("neighbor_degree").run(network.copy(), stop_condition=4)
removals = removal_node_ids(run["removals"])
print(removals)
variant = find_variant("neighbor_degree+smallest_component:order=original:target=threshold:ties=index")
print(removal_node_ids(variant.run(network, 4, dependency_removals=removals)["removals"]))
"""


def build(source: Path, target: Path) -> None:
    """Install the package in a folder of its own, without changing the environment."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "--target", target, source],
        check=True, capture_output=True, text=True,
    )


def run_script(packages: Path) -> subprocess.CompletedProcess:
    path = os.pathsep.join(filter(None, [str(packages), os.environ.get("PYTHONPATH")]))

    return subprocess.run([sys.executable, "-c", SCRIPT], env={**os.environ, "PYTHONPATH": path},
                          cwd=packages, capture_output=True, text=True)


@pytest.fixture
def example(tmp_path: Path) -> Path:
    return Path(shutil.copytree(EXAMPLE, tmp_path / "source", ignore=shutil.ignore_patterns("build", "__pycache__")))


@pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("ninja") is None, reason="it must be compiled")
class TestExternalMethod:
    def test_it_is_registered_and_uses_the_compiled_core(self, example, tmp_path):
        build(example, tmp_path / "packages")
        result = run_script(tmp_path / "packages")

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[2, 3, 4]\n[2, 4]"

    def test_a_module_compiled_with_other_headers_is_rejected(self, example, tmp_path):
        """An object with another layout must not be read."""
        cmake_file = example / "CMakeLists.txt"
        cmake_file.write_text(cmake_file.read_text().replace(
            "ndbench_add_module(", 'set(NDBENCH_DOMAIN "ndbench_another")\nndbench_add_module(', 1))
        build(example, tmp_path / "packages")
        result = run_script(tmp_path / "packages")

        assert result.returncode != 0
        assert "TypeError: neighbor_degrees(): incompatible function arguments" in result.stderr
