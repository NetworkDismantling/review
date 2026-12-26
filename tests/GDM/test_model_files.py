"""Names, features and files of the models. PyTorch is not needed."""
import networkx as nx
import numpy as np
import pytest
from graph_tool import Graph

from network_dismantling.GDM.features import FEATURES, compute_features
from network_dismantling.GDM.model_files import ModelConfig, default_models, find_models, published_grid

PUBLISHED_NAME = (
    "Fchi_degree_clustering_coefficient_degree_kcore_CL40_30_H5_5_FL100_100_1_CTrue_True_NS0.2_0.2_D0.3_0.3"
    "_BTrue_True_S0_L0.003_WD1e-05_E50_SNone"
)


def test_the_name_of_a_file_gives_the_configuration_and_back():
    config = ModelConfig.from_file_stem(PUBLISHED_NAME)

    assert config == ModelConfig(conv_layers=(40, 30), heads=(5, 5), fc_layers=(100, 100))
    assert config == ModelConfig.from_architecture("CL40_30_H5_5_FL100_100")
    assert config.file_stem == PUBLISHED_NAME
    assert config.name == "CL40_30_H5_5_FL100_100"


@pytest.mark.parametrize("other", [{"seed": 1}, {"num_epochs": 10}, {"learning_rate": 0.01}, {"features": ("degree",)}])
def test_models_trained_in_another_way_have_another_name(other):
    config = ModelConfig((5,), (1,), (100,), **other)

    assert config.name == config.file_stem
    assert ModelConfig.from_file_stem(config.file_stem) == config


@pytest.mark.parametrize("stem", ["model", PUBLISHED_NAME.replace("kcore", "coreness"), PUBLISHED_NAME + "_2"])
def test_other_files_are_not_models(stem):
    with pytest.raises(ValueError):
        ModelConfig.from_file_stem(stem)


def test_wrong_architectures():
    with pytest.raises(ValueError, match="not like"):
        ModelConfig.from_architecture("CL5_FL100")
    with pytest.raises(ValueError, match="2 convolutional layers"):
        ModelConfig.from_architecture("CL5_5_H1_FL100")


def test_the_published_grid():
    grid = published_grid()

    assert len(grid) == len(set(grid)) == 612
    # Some weights are in the repository, and all of them are recognised
    assert 0 < len(default_models()) <= len(find_models())


def test_another_folder_of_models(tmp_path, monkeypatch):
    monkeypatch.setenv("GDM_MODELS_FOLDER", str(tmp_path))
    assert find_models() == {}

    other = ModelConfig((3,), (1,), (4,))
    for stem in (PUBLISHED_NAME, other.file_stem, "notes"):
        (tmp_path / f"{stem}.h5").touch()

    assert set(find_models()) == {"CL40_30_H5_5_FL100_100", "CL3_H1_FL4"}
    assert default_models() == ["CL40_30_H5_5_FL100_100"]


def test_features():
    reference = nx.karate_club_graph()
    network = Graph(list(reference.edges), directed=False)
    degree = np.array([reference.degree(node) for node in reference]) / 17
    clustering = np.array([nx.clustering(reference, node) for node in reference])
    core_number = np.array(list(nx.core_number(reference).values()))

    features = compute_features(network, ["kcore", "chi_degree", "clustering_coefficient", "degree"])

    expected = [core_number / 4, (degree - degree.mean()) ** 2 / degree.mean(), clustering, degree]
    np.testing.assert_allclose(features, np.column_stack(expected))
    assert np.isfinite(compute_features(network, list(FEATURES))).all()


def test_no_triangles():
    """The mean of the clustering coefficient is a denominator."""
    assert compute_features(Graph([(0, 1), (1, 2)], directed=False), ["chi_lcc"]).tolist() == [[0], [0], [0]]
