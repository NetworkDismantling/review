// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstdint>
#include <utility>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "attacks.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Brute force, for the training targets.";

    m.def(
        "best_attacks",
        [](const ndbench::Graph& graph, std::int64_t removals_num) {
            ndbench::BestAttacks best = ndbench::without_gil(
                [&] { return ndbench::best_attacks(graph, removals_num); });
            return nb::make_tuple(best.lcc_size, best.num_attacks,
                                  ndbench::to_numpy(std::move(best.occurrences)));
        },
        "graph"_a, "removals_num"_a,
        "Try all the combinations of removals_num nodes, in a network with 64 nodes at most.\n\n"
        "Return the size of the smallest LCC that can be obtained, the number of combinations that\n"
        "obtain it, and how many of these contain each node.");
}
