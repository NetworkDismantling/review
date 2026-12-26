"""The published GDM weights fix which endpoint each attention vector refers to."""
import numpy as np  # noqa: F401  (before torch, to avoid OpenMP conflicts on macOS)
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from network_dismantling.GDM.models.layers.gat_conv import GATConv  # noqa: E402


def test_attention_vectors_refer_to_the_right_endpoint():
    """`att_l` weighs the node that receives the message, `att_r` its neighbour.

    PyG >= 2.5 silently swapped them, see the note in ``GATConv.forward``.
    """
    # Node 0 receives from 1 and 2, as `flow` is "target_to_source".
    edge_index = torch.tensor([[0, 0], [1, 2]])
    x = torch.tensor([[1.0], [2.0], [5.0]])

    layer = GATConv(1, 1, add_self_loops=False, bias=False)
    with torch.no_grad():
        layer.lin_l.weight.fill_(1.0)
        layer.att_l.fill_(10.0)
        layer.att_r.fill_(1.0)

    received = {}
    original_message = layer.message

    def spy(*args, **kwargs):
        received.update(kwargs)
        return original_message(*args, **kwargs)

    layer.message = spy
    layer(x, edge_index)

    assert received["alpha_l_i"].flatten().tolist() == [10.0, 10.0]
    assert received["alpha_r_j"].flatten().tolist() == [2.0, 5.0]
