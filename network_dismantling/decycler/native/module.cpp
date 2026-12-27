// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-2.0-only
#include <nanobind/nanobind.h>

#include <cstdint>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "min_sum.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Min-Sum.";

    m.def(
        "decycling_set",
        [](const ndbench::Graph& graph, std::uint32_t seed) {
            return ndbench::to_numpy(
                ndbench::without_gil([&] { return ndbench::decycling_set(graph, seed); }));
        },
        "graph"_a, "seed"_a,
        "Nodes whose removal leaves a network without cycles, by index (Braunstein et al., 2016).");

    m.def(
        "min_sum",
        [](const ndbench::Graph& graph, std::int64_t max_component_size, std::uint32_t seed) {
            return ndbench::to_numpy(ndbench::without_gil(
                [&] { return ndbench::min_sum(graph, max_component_size, seed); }));
        },
        "graph"_a, "max_component_size"_a, "seed"_a,
        "Min-Sum of Braunstein et al., without reinsertion.\n\n"
        "Return the nodes that break the cycles, by index, then those that break the trees that are left.\n"
        "The last one is not needed to reach the target: see native/min_sum.hpp.");
}
