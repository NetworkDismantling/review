// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Largest network that is accepted. The search is only feasible on much smaller ones, unless they
/// are easy to break.
constexpr std::int64_t max_exact_nodes = 256;

/// What an exact search found.
struct ExactSearch {
    /// Nodes that must be removed. If the search is not complete, at least so many are needed.
    std::int64_t removals_num;
    bool complete;
    /// The nodes to remove, in order. Empty if the search is not complete.
    std::vector<std::int64_t> removals;
};

/// Find the fewest nodes whose removal leaves no component larger than the target.
///
/// If a component is too large, at least one node of any of its connected subsets of
/// max_component_size + 1 nodes must be removed: these are the only choices to try, instead of all
/// the combinations of nodes. After a node was tried it is kept in the other branches, so that no
/// combination is tried twice. A branch is abandoned when there are more disjoint subsets of this
/// kind than nodes that can still be removed, or when the nodes to keep are a component that is too
/// large. The number of nodes to remove is increased until a solution exists, hence the first one
/// is optimal.
///
/// Only the number of nodes is the lowest possible. There may be many solutions, and the first one is
/// returned. Its nodes are in the order that makes the largest component as small as possible after
/// each removal, one at a time; among equal nodes, the one with the lowest index is first.
///
/// @param graph A network with max_exact_nodes nodes at most.
/// @param max_component_size Target size of the largest component.
/// @param max_steps Number of nodes of the search tree after which the search is given up.
/// @throws std::invalid_argument If the network is too large, or an argument is not positive.
ExactSearch exact_search(const Graph& graph, std::int64_t max_component_size, std::int64_t max_steps);

}  // namespace ndbench
