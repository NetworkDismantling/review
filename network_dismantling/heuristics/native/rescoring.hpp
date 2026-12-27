// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Node metrics that can be computed again after each removal.
enum class NodeMetric {
    /// Number of edges.
    degree,
    /// PageRank, with damping factor 0.85.
    pagerank,
    /// Leading eigenvector of the adjacency matrix.
    eigenvector,
    /// Shortest-path betweenness.
    betweenness,
};

/// Remove the node with the highest score, compute the scores again, and so on.
///
/// Only the component of the removed node changes. The other scores are kept, since the scores of
/// a component do not depend on the rest of the network, except for a factor common to all of them.
/// Scores that only differ by the rounding error are considered equal, and the first node is
/// removed. The result does not depend on the number of threads.
///
/// @param stop_condition Stop when the largest component is not larger than this.
/// @param num_threads Threads used for the betweenness. The other metrics use one.
/// @return The removed nodes, in order.
/// @throws std::invalid_argument If the number of threads is not positive.
std::vector<std::int64_t> rescored_removals(const Graph& graph, NodeMetric metric,
                                            std::int64_t stop_condition, int num_threads);

}  // namespace ndbench
