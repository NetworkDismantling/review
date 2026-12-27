// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <ndbench/components.hpp>
#include <ndbench/dismantlers.hpp>
#include <ndbench/forest.hpp>
#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

ndbench::Node checked_node(const ndbench::Components& components, std::int64_t node) {
    if (node < 0 || static_cast<std::size_t>(node) >= components.num_nodes()) {
        throw nb::index_error("the node does not exist");
    }
    return static_cast<ndbench::Node>(node);
}

using Dismantler = ndbench::Removals(const ndbench::Graph&, std::span<const std::int64_t>,
                                     std::int64_t);

template <Dismantler dismantler>
nb::tuple run_dismantler(const ndbench::Graph& graph, ndbench::NodeArray order,
                         std::int64_t stop_condition) {
    ndbench::Removals removals = ndbench::without_gil(
        [&] { return dismantler(graph, {order.data(), order.size()}, stop_condition); });
    return nb::make_tuple(ndbench::to_numpy(std::move(removals.nodes)),
                          ndbench::to_numpy(std::move(removals.lcc_sizes)),
                          ndbench::to_numpy(std::move(removals.slcc_sizes)));
}

auto tree_breaking_order(const ndbench::Graph& graph, ndbench::NodeArray removed,
                         std::int64_t max_component_size) {
    std::vector<bool> is_removed(graph.num_nodes(), false);
    for (std::size_t i = 0; i < removed.size(); ++i) {
        const std::int64_t node = removed.data()[i];
        if (node < 0 || static_cast<std::size_t>(node) >= is_removed.size()) {
            throw nb::index_error("the node does not exist");
        }
        is_removed[node] = true;
    }
    return ndbench::to_numpy(ndbench::without_gil(
        [&] { return ndbench::tree_breaking_order(graph, is_removed, max_component_size); }));
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Compiled core: graph, incremental components and dismantlers.";

    nb::class_<ndbench::Graph>(
        m, "Graph",
        "Immutable undirected graph. Nodes are the integers from 0 to num_nodes - 1.")
        .def(
            "__init__",
            [](ndbench::Graph* self, std::int64_t num_nodes, ndbench::EdgeArray edges) {
                new (self) ndbench::Graph(num_nodes, {edges.data(), edges.size()});
            },
            "num_nodes"_a, "edges"_a,
            "Build the graph from an (M, 2) array. Self-loops and parallel edges are accepted.")
        .def_prop_ro("num_nodes", &ndbench::Graph::num_nodes)
        .def_prop_ro("num_edges", &ndbench::Graph::num_edges)
        .def("simplified", &ndbench::Graph::simplified,
             "The graph without self-loops and parallel edges.");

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

    m.def("tree_breaking_order", &tree_breaking_order, "graph"_a, "removed"_a, "max_component_size"_a,
          "Order that breaks the largest tree first, at its centroid.\n\n"
          "The removed nodes are not in the forest. Return all the others: first those that break it into\n"
          "components not larger than max_component_size, then the rest by index. Raise ValueError if\n"
          "there is a cycle: self-loops and parallel edges are cycles.");
}
