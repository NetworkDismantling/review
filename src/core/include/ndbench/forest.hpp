// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Order of removal that breaks a forest into components not larger than a target.
///
/// The largest tree is always broken first, at its centroid: the node that leaves components not
/// larger than half of the tree. Among equally large trees the first is the one with the lowest root,
/// and a tree with two centroids is broken at the one closer to the root. The root is the node with the
/// lowest index in the initial trees, then the neighbor of the node whose removal detached the tree.
///
/// The strategy is that of Braunstein et al. (PNAS 2016), and the nodes are those that their program
/// chooses, ties included. The implementation is not theirs.
///
/// @param is_removed Nodes that are not in the forest.
/// @param max_component_size The target.
/// @return All the nodes of the forest: first those that break it, then the others by index.
/// @throws std::invalid_argument If there is a cycle.
std::vector<std::int64_t> tree_breaking_order(const Graph& graph,
                                              const std::vector<bool>& is_removed,
                                              std::int64_t max_component_size);

}  // namespace ndbench
