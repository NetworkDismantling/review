// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Order of removal that breaks a forest into components not larger than a target.
///
/// The largest tree is always broken first, at its centroid: the node that leaves components not
/// larger than half of the tree. From the tree breaker of Braunstein et al. (PNAS 2016,
/// https://github.com/abraunst/decycler), with the same choices when several nodes are equally good.
///
/// @param is_removed Nodes that are not in the forest.
/// @param max_component_size The target.
/// @return All the nodes of the forest: first those that break it, then the others by index.
/// @throws std::invalid_argument If there is a cycle.
std::vector<std::int64_t> tree_breaking_order(const Graph& graph,
                                              const std::vector<bool>& is_removed,
                                              std::int64_t max_component_size);

}  // namespace ndbench
