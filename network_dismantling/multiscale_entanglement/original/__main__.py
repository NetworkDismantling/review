"""Run a function of the authors. Arguments: its name, the number of nodes, the file of the edges, the output."""
import sys

import networkx as nx
import numpy as np

from network_dismantling.multiscale_entanglement.original import entanglement

if __name__ == "__main__":
    function, num_nodes, edges_file, scores_file = sys.argv[1:]
    network = nx.Graph()
    network.add_nodes_from(range(int(num_nodes)))
    network.add_edges_from(np.load(edges_file).tolist())

    scores = getattr(entanglement, function)(network)
    np.save(scores_file, [scores[node] for node in network])
