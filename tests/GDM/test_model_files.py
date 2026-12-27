"""Names, features and files of the models. PyTorch is not needed."""
import networkx as nx
import numpy as np
import pytest
from graph_tool import Graph

from network_dismantling.GDM.features import FEATURES, compute_features
from network_dismantling.GDM.model_files import ModelConfig, default_models, find_models, model_grid, parse_sizes
from network_dismantling.registry import select_variants

PUBLISHED_NAME = (
    "Fchi_degree_clustering_coefficient_degree_kcore_CL40_30_H5_5_FL100_100_1_CTrue_True_NS0.2_0.2_D0.3_0.3"
    "_BTrue_True_S0_L0.003_WD1e-05_E50_SNone"
)


def test_the_name_of_a_file_gives_the_configuration_and_back():
    config = ModelConfig.from_file_stem(PUBLISHED_NAME)

    assert config == ModelConfig(conv_layers=(40, 30), heads=(5, 5), fc_layers=(100, 100))
    assert config.file_stem == PUBLISHED_NAME


def test_the_parameters_give_the_configuration_and_back():
    config = ModelConfig((40, 30), (5, 5), (100,), seed=3)

    assert config.parameters == {
        "conv_layers": "40_30", "heads": "5_5", "fc_layers": "100",
        "features": "chi_degree_clustering_coefficient_degree_kcore",
        "seed": 3, "learning_rate": 0.003, "weight_decay": 1e-5, "num_epochs": 50,
    }
    assert ModelConfig.from_parameters(**config.parameters) == config


@pytest.mark.parametrize("other", [{"seed": 1}, {"num_epochs": 10}, {"learning_rate": 0.01}, {"features": ("degree",)}])
def test_models_trained_in_another_way_have_another_name(other):
    config = ModelConfig((5,), (1,), (100,), **other)

    assert config.file_stem != ModelConfig((5,), (1,), (100,)).file_stem
    assert ModelConfig.from_file_stem(config.file_stem) == config


@pytest.mark.parametrize("stem", ["model", PUBLISHED_NAME.replace("kcore", "coreness"), PUBLISHED_NAME + "_2"])
def test_other_files_are_not_models(stem):
    with pytest.raises(ValueError):
        ModelConfig.from_file_stem(stem)


def test_wrong_architectures():
    with pytest.raises(ValueError, match="'5,5' is not like 40_30"):
        parse_sizes("5,5")
    with pytest.raises(ValueError, match="2 convolutional layers"):
        ModelConfig((5, 5), (1,), (100,))


def test_the_published_grid():
    grid = model_grid()

    assert len(grid) == len(set(grid)) == 612
    # Some weights are in the repository, and all of them are recognised
    assert 0 < len(default_models()) <= len(find_models())


def test_a_grid_only_has_the_models_that_exist():
    grid = model_grid(conv_layers=[(5,), (5, 5)], heads=[(1,), (2,), (1, 1)], fc_layers=[(100,)], seed=[0, 1])

    assert [(config.conv_layers, config.heads, config.seed) for config in grid] == [
        ((5,), (1,), 0), ((5,), (1,), 1), ((5,), (2,), 0), ((5,), (2,), 1), ((5, 5), (1, 1), 0), ((5, 5), (1, 1), 1),
    ]


def test_the_models_can_be_chosen_by_their_parameters():
    [best] = select_variants("GDM")
    [some] = select_variants("GDM:heads=5_5")
    [one] = select_variants("GDM:conv_layers=50_50:heads=5_5:fc_layers=40_40_40")[0].candidates

    assert [ModelConfig.from_parameters(**variant.parameters) for variant in best.candidates] == default_models()
    assert [variant.key for variant in some.candidates] == [
        variant.key for variant in best.candidates if variant.parameters["heads"] == "5_5"
    ]
    assert [variant.parameters for variant in select_variants("GDMR:heads=5_5")[0].candidates] == [
        variant.parameters for variant in some.candidates
    ]
    assert one.short_key == "GDM:conv_layers=50_50:fc_layers=40_40_40:heads=5_5"
    with pytest.raises(ValueError, match="cannot be run with this combination"):
        select_variants("GDM:conv_layers=50_50:heads=1")


def test_another_folder_of_models(tmp_path, monkeypatch):
    monkeypatch.setenv("GDM_MODELS_FOLDER", str(tmp_path))
    assert find_models() == {}

    other = ModelConfig((3,), (1,), (4,))
    for stem in (PUBLISHED_NAME, other.file_stem, "notes"):
        (tmp_path / f"{stem}.h5").touch()

    published = ModelConfig((40, 30), (5, 5), (100, 100))
    assert set(find_models()) == {published, other}
    assert default_models() == [published]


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
