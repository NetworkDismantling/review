"""Training and predictions of the models."""
import logging

import networkx as nx
import numpy as np
import pytest
from graph_tool import Graph

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from network_dismantling.GDM import inference  # noqa: E402
from network_dismantling.GDM.inference import load_model, make_edge_index, predict  # noqa: E402
from network_dismantling.GDM.model_files import ModelConfig, default_models  # noqa: E402
from network_dismantling.GDM.models import GAT_Model  # noqa: E402
from network_dismantling.GDM.train import load_training_networks, save_weights, train_model  # noqa: E402

CONFIG = ModelConfig((4, 3), (2, 2), (8,), num_epochs=30, learning_rate=0.01)


@pytest.fixture(autouse=True)
def no_known_input(monkeypatch):
    monkeypatch.setattr(inference, "_last_input", None)


@pytest.fixture
def network():
    """The karate club, with a tree attached to it: vertices from 34 on are not in the 2-core."""
    edges = [*nx.karate_club_graph().edges, (33, 34), (34, 35), (34, 36)]

    return Graph(edges, directed=False)


@pytest.fixture
def models_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("GDM_MODELS_FOLDER", str(tmp_path))
    torch.manual_seed(0)
    save_weights(GAT_Model(CONFIG), tmp_path / f"{CONFIG.file_stem}.h5")

    return tmp_path


def test_both_the_directions_of_the_edges():
    edge_index = make_edge_index(Graph([(0, 1), (2, 1)], directed=False))

    assert edge_index.dtype == torch.int64
    assert sorted(edge_index.T.tolist()) == [[0, 1], [1, 0], [1, 2], [2, 1]]


def test_one_score_for_each_node(network):
    x = torch.rand(network.num_vertices(), 4)

    scores = GAT_Model(CONFIG).eval()(x, make_edge_index(network))

    assert scores.shape == (network.num_vertices(),)
    assert ((scores > 0) & (scores < 1)).all()


def test_weights_can_be_loaded_again(models_folder, network):
    torch.manual_seed(0)
    model = GAT_Model(CONFIG).eval()
    x, edge_index = torch.rand(network.num_vertices(), 4), make_edge_index(network)

    loaded = load_model(models_folder / f"{CONFIG.file_stem}.h5")

    assert torch.equal(loaded(x, edge_index), model(x, edge_index))


def test_weights_of_another_model_are_rejected(models_folder):
    path = models_folder / f"{CONFIG.file_stem}.h5"
    weights = torch.load(path)
    del weights["linear_layers.0.bias"]
    torch.save(weights, path)

    with pytest.raises(RuntimeError, match="linear_layers.0.bias"):
        load_model(path)


def test_the_published_weights_can_be_loaded():
    """And give different scores to different nodes."""
    [name, *_] = default_models()
    star = Graph([(0, i) for i in range(1, 6)] + [(1, 2)], directed=False)

    scores, elapsed = predict(star, name)

    assert elapsed > 0
    assert scores.argmax() == 0


def test_the_two_core_is_seen_as_the_whole_network(models_folder, network):
    core = Graph(list(nx.karate_club_graph().edges), directed=False)
    in_core = np.arange(34) != 11  # The only one of the club with one neighbour
    core.remove_vertex(11)

    scores, _ = predict(network, CONFIG.name, two_core_only=True)

    # The last vertex takes the place of a removed one, unless the order is kept: compare as sets
    expected, _ = predict(core, CONFIG.name)
    assert (scores[34:] == 0).all() and scores[11] == 0
    np.testing.assert_allclose(np.sort(scores[:34][in_core]), np.sort(expected), rtol=1e-5)


def test_trees_have_no_two_core(models_folder):
    scores, _ = predict(Graph([(0, 1), (1, 2)], directed=False), CONFIG.name, two_core_only=True)

    assert scores.tolist() == [0, 0, 0]


def test_the_input_is_not_reused_for_another_network(models_folder, network):
    other = Graph([(0, 1), (1, 2), (2, 0)], directed=False)
    expected = [predict(graph, CONFIG.name, two_core_only)[0] for graph in (network, other) for two_core_only in (0, 1)]
    for graph, name in ((network, "a"), (other, "b")):
        graph.graph_properties["network_hash"] = graph.new_graph_property("string", name)

    scores = [predict(graph, CONFIG.name, two_core_only)[0] for graph in (network, other) for two_core_only in (0, 1)]

    assert all(map(np.array_equal, scores, expected))


def test_a_model_can_learn(tmp_path, caplog):
    """The target is easy to tell from the features: the nodes of the core of a network."""
    for seed in range(6):
        reference = nx.barabasi_albert_graph(25, 1 + seed % 3, seed=seed)
        network = Graph(list(reference.edges), directed=False)
        degree = network.get_out_degrees(network.get_vertices())
        network.vertex_properties["target"] = network.new_vertex_property("double", vals=degree >= np.sort(degree)[-5])
        network.save(str(tmp_path / f"{seed}.gt"))
    networks = load_training_networks(tmp_path, CONFIG.features, "target")

    model = train_model(CONFIG, networks)

    with torch.inference_mode():
        scores = torch.cat([model(network.x, network.edge_index) for network in networks])
    y = torch.cat([network.y for network in networks])
    assert not model.training
    assert torch.nn.functional.mse_loss(scores, y) < 0.5 * y.var()
    assert scores[y == 1].mean() > 2 * scores[y == 0].mean()

    # The same seed gives the same model
    again = train_model(CONFIG, networks, logger=logging.getLogger(__name__))
    assert all(torch.equal(*pair) for pair in zip(model.state_dict().values(), again.state_dict().values()))


def test_the_target_may_be_text(tmp_path):
    network = Graph([(0, 1), (1, 2)], directed=False)
    network.vertex_properties["t"] = network.new_vertex_property("string", vals=["", "0.5", "1"])
    network.save(str(tmp_path / "path.gt"))

    [loaded] = load_training_networks(tmp_path, CONFIG.features, "t")

    assert loaded.y.tolist() == [0, 0.5, 1]
    assert loaded.x.shape == (3, 4)
    with pytest.raises(ValueError, match="no vertex property 'other'"):
        load_training_networks(tmp_path, CONFIG.features, "other")
