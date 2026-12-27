// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// The best ways to remove a given number of nodes: those that leave the smallest LCC.
struct BestAttacks {
    std::int64_t lcc_size;
    std::int64_t num_attacks;
    std::vector<std::int64_t> occurrences;  ///< For each node, how many of the attacks remove it.
};

/// Try all the combinations of nodes.
///
/// @param graph A network with 64 nodes at most.
/// @param removals_num Number of nodes to remove.
/// @throws std::invalid_argument If there are too many nodes, or fewer than those to remove.
BestAttacks best_attacks(const Graph& graph, std::int64_t removals_num);

}  // namespace ndbench
