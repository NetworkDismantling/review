from logging import Logger, getLogger

from graph_tool import Graph

from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Variant
from network_dismantling.vertex_entanglement.entanglement import vertex_entanglement_scores


@dismantling_method(
    name="Vertex Entanglement",
    short_name=r"$\mathrm{VE}$",
    description=("Remove first the nodes with the lowest entanglement, computed once: the change of the spectral "
                 "entropy of the network if the node and its neighbors blend."),
    variants=[
        Variant(
            "vertex_entanglement_reinsertion",
            reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
        ),
    ],
    source="https://github.com/Yiminghh/VertexEntanglement",
    citation="Huang, Y., Wang, H., Ren, XL. et al. Identifying key players in complex networks via network entanglement. Commun Phys 7, 19 (2024). https://doi.org/10.1038/s42005-023-01483-8",
)
@dismantler_wrapper
def vertex_entanglement(network: Graph,
                        num_threads: int = 1,
                        logger: Logger = getLogger("dummy"),
                        **kwargs):
    # The nodes with the lowest entanglement are removed first
    return -vertex_entanglement_scores(network, num_threads=num_threads, logger=logger)
