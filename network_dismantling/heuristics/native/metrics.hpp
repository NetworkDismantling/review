// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// A connected component, whose nodes are numbered from 0. Same format as `Graph`.
struct Subgraph {
    std::vector<Node> nodes;  ///< Index of each node in the whole network, in ascending order.
    std::vector<std::size_t> offsets;
    std::vector<Node> targets;

    [[nodiscard]] std::size_t num_nodes() const noexcept { return nodes.size(); }
    [[nodiscard]] std::size_t degree(std::size_t node) const noexcept {
        return offsets[node + 1] - offsets[node];
    }
    [[nodiscard]] std::span<const Node> neighbors(std::size_t node) const noexcept {
        return {targets.data() + offsets[node], targets.data() + offsets[node + 1]};
    }
};

/// PageRank with damping factor 0.85, not normalized: the solution of x = 1 + 0.85 A D^-1 x.
///
/// In the PageRank of the whole network, the nodes of all the components have the same factor.
///
/// @param[in,out] scores Starting point, better if close to the solution, and then the result.
void compute_pagerank(const Subgraph& component, std::vector<double>& scores);

/// Leading eigenvector of the adjacency matrix, with norm 1 and no negative entries.
///
/// The iterations are limited: if the first two eigenvalues are very close, as in road networks, the
/// relative residual can be about 1e-10 instead of 1e-12.
///
/// @param[in,out] scores Starting point, with no negative entries, and then the result.
/// @return The eigenvalue. In a network, the eigenvector is that of the component with the highest.
double compute_eigenvector(const Subgraph& component, std::vector<double>& scores);

/// Betweenness, counting every pair of nodes twice and without normalization.
///
/// Branches that are trees are not visited, as their contribution is known (Baglioni et al., 2012).
/// The algorithm is then the one of Brandes (2001), with a part of the sources for each thread.
///
/// @param num_threads Number of threads. The result is always the same.
void compute_betweenness(const Subgraph& component, std::vector<double>& scores, int num_threads);

}  // namespace ndbench
