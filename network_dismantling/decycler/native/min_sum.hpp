// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Nodes whose removal leaves a network without cycles (Braunstein et al., PNAS 2016).
///
/// The Min-Sum algorithm: each node of the 2-core sends messages to its neighbors, that say how much it
/// would cost to remove it, or to have it become a leaf after a number of steps. A growing
/// reinforcement makes the messages converge to a solution.
///
/// The nodes, the parameters and the rounding are those of the program of the authors, on Linux and
/// with the seed 1.
///
/// @param seed Seed of the order in which the nodes are updated.
/// @return The nodes, by index.
std::vector<std::int64_t> decycling_set(const Graph& graph, std::uint32_t seed);

/// The nodes of decycling_set(), then those that break the trees that are left.
///
/// As in the program of the authors, the last node belongs to a tree that is already small enough.
/// It is not needed to reach the target, but the reinsertion starts from all of them.
///
/// @param max_component_size Target size of the components.
/// @param seed See decycling_set().
/// @return The nodes to remove, in order.
/// @throws std::runtime_error If the algorithm did not find a solution, and there still are cycles.
std::vector<std::int64_t> min_sum(const Graph& graph, std::int64_t max_component_size,
                                  std::uint32_t seed);

}  // namespace ndbench
