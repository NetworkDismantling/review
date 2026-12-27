// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstdint>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "collective_influence.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Collective Influence.";

    m.def(
        "collective_influence",
        [](const ndbench::Graph& graph, int l, std::int64_t stop_condition) {
            return ndbench::to_numpy(ndbench::without_gil([&] {
                return ndbench::collective_influence(graph, l, stop_condition);
            }));
        },
        "graph"_a, "l"_a, "stop_condition"_a,
        "Collective Influence of Morone et al., with its reinsertion. l is the radius of the ball.\n\n"
        "Return the nodes to remove, in order. The size of the largest component may be not larger\n"
        "than stop_condition before the last one, because of the order given by the reinsertion.");
}
