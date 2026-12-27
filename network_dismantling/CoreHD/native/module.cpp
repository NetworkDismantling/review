// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstdint>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "core_hd.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "CoreHD.";

    m.def(
        "core_hd",
        [](const ndbench::Graph& graph, std::int64_t max_component_size) {
            return ndbench::to_numpy(ndbench::without_gil(
                [&] { return ndbench::core_hd(graph, max_component_size); }));
        },
        "graph"_a, "max_component_size"_a,
        "CoreHD of Zdeborova et al., without its reinsertion.\n\n"
        "Return the nodes to remove, in order: first those that break the cycles, then those that\n"
        "break the trees larger than max_component_size.");
}
