"""Networks are found in files and directories, compressed or not."""
import logging
import lzma

import pytest
from graph_tool import Graph

from network_dismantling.common.dataset_providers import find_networks, load_network, network_name


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "nested").mkdir()
    path = Graph([(0, 1), (1, 2)], directed=False)
    path.save(str(tmp_path / "b.v1.gt"))
    path.save(str(tmp_path / "nested" / "a.graphml"))
    (tmp_path / "c.gt.xz").write_bytes(lzma.compress((tmp_path / "b.v1.gt").read_bytes()))
    (tmp_path / "notes.txt").touch()

    return tmp_path


def names(paths):
    return sorted(map(network_name, paths))


def test_directories_are_searched_without_their_subdirectories(folder):
    assert names(find_networks([folder])) == ["b.v1", "c"]
    assert names(find_networks([folder, folder / "nested"])) == ["a", "b.v1", "c"]
    assert names(find_networks([folder, folder / "nested"], ["a*", "c"])) == ["a", "c"]


def test_a_file_is_found_once_and_is_not_filtered(folder):
    assert names(find_networks([folder / "c.gt.xz", folder], ["c"])) == ["c"]
    assert names(find_networks([folder / "c.gt.xz"], ["a"])) == ["c"]


def test_wrong_locations(folder):
    with pytest.raises(FileNotFoundError):
        find_networks([folder / "missing"])
    with pytest.raises(ValueError, match="notes.txt"):
        find_networks([folder / "notes.txt"])


def test_compressed_networks_are_loaded(folder):
    networks = [load_network(path, logging.getLogger("test")) for path in find_networks([folder, folder / "nested"])]

    assert [network.num_edges() for network in networks] == [2, 2, 2]
