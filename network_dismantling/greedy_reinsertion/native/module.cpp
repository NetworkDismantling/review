// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstdint>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "reinsertion.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Greedy reinsertion.";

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
        [](const ndbench::Graph& graph, ndbench::NodeArray removed, std::int64_t max_component_size,
           ndbench::ReinsertionCriterion criterion) {
            return ndbench::to_numpy(ndbench::without_gil([&] {
                return ndbench::greedy_reinsertion(graph, {removed.data(), removed.size()},
                                                   max_component_size, criterion);
            }));
        },
        "graph"_a, "removed"_a, "max_component_size"_a, "criterion"_a,
        "Put back removed nodes one at a time, choosing the best one at every step.\n\n"
        "Nodes that would create a component larger than max_component_size are never put back. If\n"
        "more nodes are equally good, the first in the sequence is put back. Return the nodes put\n"
        "back, in order. If there are removed nodes, at least one is left out.");
}
