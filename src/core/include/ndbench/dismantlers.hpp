// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Sequence of removals, with the size of the components after each of them.
struct Removals {
    std::vector<std::int64_t> nodes;
    std::vector<std::int64_t> lcc_sizes;
    std::vector<std::int64_t> slcc_sizes;
};

/// Remove the nodes in the given order, skipping those outside the largest component.
///
/// A skipped node is considered again later, since its component may become the largest one. At
/// every step the node removed is the first in the order that belongs to a component of maximum
/// size: if there are several, the order decides among them.
///
/// @param order All the nodes to remove, each at most once.
/// @param stop_condition Stop when the largest component is not larger than this.
/// @throws std::invalid_argument If a node of the order does not exist or is repeated.
Removals lcc_threshold_dismantler(const Graph& graph, std::span<const std::int64_t> order,
                                  std::int64_t stop_condition);

/// Remove the cycles in the given order, then break the trees that are left.
///
/// While there is a 2-core, the node removed is the first in the order that belongs to the largest
/// component of the 2-core. Then the network is a forest, and its largest tree is broken at the
/// node that leaves the smallest components (Braunstein et al., 2016), whatever the order.
/// If several components are the largest, the one with the lowest node is chosen.
///
/// @param order The nodes of the initial 2-core, each once. Other nodes are ignored.
/// @param stop_condition Stop when the largest component of the network is not larger than this.
/// @throws std::invalid_argument If a node of the order does not exist or is repeated, or a node
///     of the 2-core is missing.
Removals two_core_threshold_dismantler(const Graph& graph, std::span<const std::int64_t> order,
                                       std::int64_t stop_condition);

}  // namespace ndbench
