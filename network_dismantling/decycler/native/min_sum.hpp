// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace min_sum {

/// Nodes whose removal leaves a network without cycles (Braunstein et al., PNAS 2016).
///
/// The Min-Sum algorithm: each node of the 2-core sends messages to its neighbors, that say how much it
/// would cost to remove it, or to have it become a leaf after a number of steps. A growing
/// reinforcement makes the messages converge to a solution. If they do not, there still are cycles.
///
/// The nodes, the parameters and the rounding are those of the program of the authors, on Linux and
/// with the seed 1.
///
/// @param num_nodes Number of nodes.
/// @param endpoints Endpoints of the edges, one pair after the other. Loops and parallel edges are ignored.
/// @param seed Seed of the order in which the nodes are updated.
/// @return The nodes, by index.
/// @throws std::invalid_argument If an endpoint is not a node, or there are too many nodes.
std::vector<std::int64_t> decycling_set(std::int64_t num_nodes, std::span<const std::int64_t> endpoints,
                                        std::uint32_t seed);

}  // namespace min_sum
