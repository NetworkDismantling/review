// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "graph.hpp"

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

}  // namespace ndbench
