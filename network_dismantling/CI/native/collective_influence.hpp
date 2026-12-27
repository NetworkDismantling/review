// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Collective Influence (Morone and Makse, Nature 2015; Morone et al., Scientific Reports 2016).
///
/// Remove the node with the highest influence, update the influence of those around it, and so on
/// until the target is reached. Then put all of them back, starting from those that join the
/// fewest components: the last ones to be put back are the first ones to remove.
///
/// The influence of a node with degree k is (k - 1) times the sum of (k_j - 1) for the nodes j at
/// distance l. This function gives the same result as the code of the authors, ties included.
///
/// @param l Radius of the ball around each node.
/// @param stop_condition Target size of the largest component.
/// @return The nodes to remove, in order. Because of the new order, the target may be reached
///     before the last one.
/// @throws std::invalid_argument If l is negative.
std::vector<std::int64_t> collective_influence(const Graph& graph, int l,
                                               std::int64_t stop_condition);

}  // namespace ndbench
