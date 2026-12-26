import numpy as np

from network_dismantling.common.removal import Removal, removal_node_ids


def test_every_representation_gives_the_same_ids():
    # The dismantlers return Removal objects, the storage layer mappings, the callers plain IDs.
    assert removal_node_ids([Removal(1, 7, 0.5, 10, 2), Removal(2, 3, 0.4, 8, 2)]) == [7, 3]
    assert removal_node_ids([{"id": 7}, {"id": 3}]) == [7, 3]
    assert removal_node_ids(np.array([7, 3])) == [7, 3]
