// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "attacks.hpp"
#include "collective_influence.hpp"
#include "components.hpp"
#include "dismantlers.hpp"
#include "graph.hpp"
#include "reinsertion.hpp"
#include "rescoring.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using EdgeArray = nb::ndarray<const std::int64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using NodeArray = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

/// Give the vector to NumPy, without copying it.
nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>> to_numpy(std::vector<std::int64_t>&& values) {
    auto* owned = new std::vector<std::int64_t>(std::move(values));
    nb::capsule owner(owned, [](void* pointer) noexcept {
        delete static_cast<std::vector<std::int64_t>*>(pointer);
    });
    return {owned->data(), {owned->size()}, owner};
}

ndbench::Node checked_node(const ndbench::Components& components, std::int64_t node) {
    if (node < 0 || static_cast<std::size_t>(node) >= components.num_nodes()) {
        throw nb::index_error("the node does not exist");
    }
    return static_cast<ndbench::Node>(node);
}

using Dismantler = ndbench::Removals(const ndbench::Graph&, std::span<const std::int64_t>,
                                     std::int64_t);

template <Dismantler dismantler>
nb::tuple run_dismantler(const ndbench::Graph& graph, NodeArray order,
                         std::int64_t stop_condition) {
    ndbench::Removals removals;
    {
        nb::gil_scoped_release release;
        removals = dismantler(graph, {order.data(), order.size()}, stop_condition);
    }
    return nb::make_tuple(to_numpy(std::move(removals.nodes)),
                          to_numpy(std::move(removals.lcc_sizes)),
                          to_numpy(std::move(removals.slcc_sizes)));
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Compiled core: graph, incremental components, dismantlers, node metrics, reinsertion and brute "
              "force.";

    nb::class_<ndbench::Graph>(
        m, "Graph",
        "Immutable undirected graph. Nodes are the integers from 0 to num_nodes - 1.")
        .def(
            "__init__",
            [](ndbench::Graph* self, std::int64_t num_nodes, EdgeArray edges) {
                new (self) ndbench::Graph(num_nodes, {edges.data(), edges.size()});
            },
            "num_nodes"_a, "edges"_a,
            "Build the graph from an (M, 2) array. Self-loops and parallel edges are accepted.")
        .def_prop_ro("num_nodes", &ndbench::Graph::num_nodes)
        .def_prop_ro("num_edges", &ndbench::Graph::num_edges);

    nb::class_<ndbench::Components>(
        m, "Components",
        "Connected components of a graph whose nodes are removed one at a time.\n\n"
        "Removed nodes do not belong to any component. The cost of a removal depends on the\n"
        "size of the smaller fragments, not on the size of the network.")
        .def(nb::init<const ndbench::Graph&>(), "graph"_a, nb::keep_alive<1, 2>())
        .def(
            "remove",
            [](ndbench::Components& self, std::int64_t node) {
                self.remove(checked_node(self, node));
            },
            "node"_a, "Remove a node. Raise ValueError if it was already removed.")
        .def(
            "in_lcc",
            [](const ndbench::Components& self, std::int64_t node) {
                return self.in_lcc(checked_node(self, node));
            },
            "node"_a,
            "Whether the node belongs to a largest component. Several components of the same\n"
            "size are all the largest.")
        .def_prop_ro("lcc_size", &ndbench::Components::lcc_size,
                     "Size of the largest component.")
        .def_prop_ro("slcc_size", &ndbench::Components::slcc_size,
                     "Size of the second largest component, 0 if there is none.");

    m.def(
        "lcc_threshold_dismantler", &run_dismantler<ndbench::lcc_threshold_dismantler>,
        "graph"_a, "order"_a, "stop_condition"_a,
        "Remove the nodes in the given order, skipping those outside the largest component.\n\n"
        "At every step the node removed is the first in the order that belongs to a component\n"
        "of maximum size. Stop when the largest component is not larger than stop_condition.\n\n"
        "Return three arrays: the removed nodes, and the sizes of the largest and of the second\n"
        "largest component after each removal.");

    m.def(
        "two_core_threshold_dismantler", &run_dismantler<ndbench::two_core_threshold_dismantler>,
        "graph"_a, "order"_a, "stop_condition"_a,
        "Remove the cycles in the given order, then break the trees that are left.\n\n"
        "While there is a 2-core, the node removed is the first in the order that belongs to the\n"
        "largest component of the 2-core. The order must have all the nodes of the initial 2-core.\n"
        "Then the largest tree is broken at its centroid, whatever the order.\n\n"
        "The arguments and the arrays returned are those of lcc_threshold_dismantler.");

    nb::enum_<ndbench::ReinsertionCriterion>(m, "ReinsertionCriterion",
                                             "Which of the removed nodes is put back first.")
        .value("SMALLEST_COMPONENT", ndbench::ReinsertionCriterion::smallest_component,
               "The one that ends up in the smallest component.")
        .value("FEWEST_COMPONENTS", ndbench::ReinsertionCriterion::fewest_components,
               "The one that joins the fewest components.")
        .value("SMALLEST_LCC", ndbench::ReinsertionCriterion::smallest_lcc,
               "The one that gives the smallest LCC.");

    m.def(
        "greedy_reinsertion",
        [](const ndbench::Graph& graph, NodeArray removed, std::int64_t max_component_size,
           ndbench::ReinsertionCriterion criterion) {
            std::vector<std::int64_t> reinserted;
            {
                nb::gil_scoped_release release;
                reinserted = ndbench::greedy_reinsertion(
                    graph, {removed.data(), removed.size()}, max_component_size, criterion);
            }
            return to_numpy(std::move(reinserted));
        },
        "graph"_a, "removed"_a, "max_component_size"_a, "criterion"_a,
        "Put back removed nodes one at a time, choosing the best one at every step.\n\n"
        "Nodes that would create a component larger than max_component_size are never put back. If\n"
        "more nodes are equally good, the first in the sequence is put back. Return the nodes put\n"
        "back, in order. If there are removed nodes, at least one is left out.");

    nb::enum_<ndbench::NodeMetric>(m, "NodeMetric",
                                   "Node metrics that can be computed again after each removal.")
        .value("DEGREE", ndbench::NodeMetric::degree, "Number of edges.")
        .value("PAGERANK", ndbench::NodeMetric::pagerank, "PageRank, with damping factor 0.85.")
        .value("EIGENVECTOR", ndbench::NodeMetric::eigenvector,
               "Leading eigenvector of the adjacency matrix.")
        .value("BETWEENNESS", ndbench::NodeMetric::betweenness, "Shortest-path betweenness.");

    m.def(
        "rescored_removals",
        [](const ndbench::Graph& graph, ndbench::NodeMetric metric, std::int64_t stop_condition,
           int num_threads) {
            std::vector<std::int64_t> removed;
            {
                nb::gil_scoped_release release;
                removed = ndbench::rescored_removals(graph, metric, stop_condition, num_threads);
            }
            return to_numpy(std::move(removed));
        },
        "graph"_a, "metric"_a, "stop_condition"_a, "num_threads"_a = 1,
        "Remove the node with the highest score, compute the scores again, and so on.\n\n"
        "Stop when the largest component is not larger than stop_condition. If more nodes have the\n"
        "same score, except for the rounding error, the first is removed. Return the removed nodes,\n"
        "in order. They do not depend on num_threads.");

    m.def(
        "collective_influence",
        [](const ndbench::Graph& graph, int l, std::int64_t stop_condition) {
            std::vector<std::int64_t> removed;
            {
                nb::gil_scoped_release release;
                removed = ndbench::collective_influence(graph, l, stop_condition);
            }
            return to_numpy(std::move(removed));
        },
        "graph"_a, "l"_a, "stop_condition"_a,
        "Collective Influence of Morone et al., with its reinsertion. l is the radius of the ball.\n\n"
        "Return the nodes to remove, in order. The size of the largest component may be not larger\n"
        "than stop_condition before the last one, because of the order given by the reinsertion.");

    m.def(
        "best_attacks",
        [](const ndbench::Graph& graph, std::int64_t removals_num) {
            ndbench::BestAttacks best;
            {
                nb::gil_scoped_release release;
                best = ndbench::best_attacks(graph, removals_num);
            }
            return nb::make_tuple(best.lcc_size, best.num_attacks,
                                  to_numpy(std::move(best.occurrences)));
        },
        "graph"_a, "removals_num"_a,
        "Try all the combinations of removals_num nodes, in a network with 64 nodes at most.\n\n"
        "Return the size of the smallest LCC that can be obtained, the number of combinations that\n"
        "obtain it, and how many of these contain each node.");
}
