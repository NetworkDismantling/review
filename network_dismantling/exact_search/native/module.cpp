// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstdint>
#include <utility>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "exact_search.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Optimal dismantling of small networks.";
    m.attr("MAX_NODES") = ndbench::max_exact_nodes;

    m.def(
        "exact_search",
        [](const ndbench::Graph& graph, std::int64_t max_component_size, std::int64_t max_steps) {
            ndbench::ExactSearch found = ndbench::without_gil(
                [&] { return ndbench::exact_search(graph, max_component_size, max_steps); });
            return nb::make_tuple(found.removals_num, found.complete,
                                  ndbench::to_numpy(std::move(found.removals)));
        },
        "graph"_a, "max_component_size"_a, "max_steps"_a,
        "Find the fewest nodes whose removal leaves no component larger than max_component_size.\n\n"
        "Return their number, whether the search is complete, and the nodes, in order. If it is not\n"
        "complete, because it needs more than max_steps steps, at least so many nodes are needed.");
}
