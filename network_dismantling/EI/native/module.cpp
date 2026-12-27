// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
#include <nanobind/nanobind.h>

#include <cstdint>
#include <stdexcept>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "explosive_immunization.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Explosive Immunization.";

    m.def(
        "explosive_immunization",
        [](const ndbench::Graph& graph, std::int64_t switch_size, int sigma, std::int64_t candidates,
           std::uint32_t seed) {
            if (sigma != 1 && sigma != 2) throw std::invalid_argument("sigma must be 1 or 2");
            const auto score = static_cast<ndbench::ImmunizationScore>(sigma);
            return ndbench::to_numpy(ndbench::without_gil([&] {
                return ndbench::explosive_immunization(graph, switch_size, score, candidates, seed);
            }));
        },
        "graph"_a, "switch_size"_a, "sigma"_a, "candidates"_a, "seed"_a,
        "Explosive Immunization of Clusella et al.\n\n"
        "The nodes are added with sigma 1 until a component is larger than switch_size, and then with\n"
        "the given sigma. Return all the nodes, in order of removal: the last that was added is the first.");
}
