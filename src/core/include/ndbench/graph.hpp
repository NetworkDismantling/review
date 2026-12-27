// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ndbench {

/// Index of a node, from 0 to num_nodes - 1.
using Node = std::int32_t;

/// Immutable undirected graph, in compressed sparse row format.
///
/// Every edge is stored in both directions. Self-loops and parallel edges are accepted: they do
/// not change the connected components.
class Graph {
public:
    /// @param num_nodes Number of nodes.
    /// @param endpoints Endpoints of the edges, one pair after the other.
    /// @throws std::invalid_argument If an endpoint is not a node, or there are too many nodes.
    Graph(std::int64_t num_nodes, std::span<const std::int64_t> endpoints);

    [[nodiscard]] std::size_t num_nodes() const noexcept { return offsets_.size() - 1; }
    [[nodiscard]] std::size_t num_edges() const noexcept { return targets_.size() / 2; }

    [[nodiscard]] std::span<const Node> neighbors(Node node) const noexcept {
        return {targets_.data() + offsets_[node], targets_.data() + offsets_[node + 1]};
    }

    /// The graph without self-loops and parallel edges. The neighbors keep their order.
    [[nodiscard]] Graph simplified() const;

private:
    Graph(std::vector<std::size_t> offsets, std::vector<Node> targets) noexcept
        : offsets_(std::move(offsets)), targets_(std::move(targets)) {}

    std::vector<std::size_t> offsets_;
    std::vector<Node> targets_;
};

}  // namespace ndbench
