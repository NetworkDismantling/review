// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
#include <nanobind/nanobind.h>

#include <cstdint>
#include <stdexcept>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "gnd.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Generalized Network Dismantling, and its ensemble version.";

    m.def(
        "gnd",
        [](const ndbench::Graph& graph, std::int64_t max_component_size, std::uint32_t seed) {
            return ndbench::to_numpy(ndbench::without_gil(
                [&] { return ndbench::gnd(graph, max_component_size, seed); }));
        },
        "graph"_a, "max_component_size"_a, "seed"_a,
        "Generalized Network Dismantling of Ren et al., with unit costs and without reinsertion.\n\n"
        "Return the nodes to remove, in order.");

    m.def(
        "ensemble_gnd_run",
        [](const ndbench::Graph& graph, std::int64_t max_component_size, std::int64_t seed) {
            return ndbench::to_numpy(ndbench::without_gil(
                [&] { return ndbench::ensemble_gnd_run(graph, max_component_size, seed); }));
        },
        "graph"_a, "max_component_size"_a, "seed"_a,
        "A run of Ensemble GND of Ren and Antulov-Fantulin, with unit costs.\n\n"
        "Return the nodes to remove, in order. The runs are independent, and can be in different threads.");

    m.def(
        "ensemble_seeds",
        [](std::int64_t num_runs, std::uint32_t seed) {
            if (num_runs < 1) throw std::invalid_argument("there must be at least one run");
            return ndbench::to_numpy(ndbench::ensemble_seeds(num_runs, seed));
        },
        "num_runs"_a, "seed"_a, "The seeds of the runs of an ensemble: they depend on their number.");
}
