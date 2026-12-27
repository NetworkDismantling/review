// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <ndbench/graph.hpp>

#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ndbench {

Graph::Graph(std::int64_t num_nodes, std::span<const std::int64_t> endpoints) {
    // Component labels are as many as twice the nodes, and use the same integer type
    if (num_nodes < 0 || num_nodes > std::numeric_limits<Node>::max() / 2) {
        throw std::invalid_argument("invalid number of nodes");
    }
    if (endpoints.size() % 2 != 0) {
        throw std::invalid_argument("every edge must have two endpoints");
    }

    offsets_.assign(static_cast<std::size_t>(num_nodes) + 1, 0);
    for (const auto endpoint : endpoints) {
        if (endpoint < 0 || endpoint >= num_nodes) {
            throw std::invalid_argument("the endpoint of an edge is not a node of the graph");
        }
        ++offsets_[endpoint + 1];
    }
    std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());

    targets_.resize(endpoints.size());
    std::vector<std::size_t> next(offsets_.begin(), offsets_.end() - 1);
    for (std::size_t i = 0; i < endpoints.size(); i += 2) {
        const auto source = endpoints[i];
        const auto target = endpoints[i + 1];
        targets_[next[source]++] = static_cast<Node>(target);
        targets_[next[target]++] = static_cast<Node>(source);
    }
}

Graph Graph::simplified() const {
    std::vector<std::size_t> offsets;
    std::vector<Node> targets;
    offsets.reserve(offsets_.size());
    offsets.push_back(0);
    std::vector<Node> last_source(num_nodes(), -1);
    for (Node node = 0; node < static_cast<Node>(num_nodes()); ++node) {
        last_source[node] = node;
        for (const Node neighbor : neighbors(node)) {
            if (last_source[neighbor] == node) continue;
            last_source[neighbor] = node;
            targets.push_back(neighbor);
        }
        offsets.push_back(targets.size());
    }
    return {std::move(offsets), std::move(targets)};
}

}  // namespace ndbench
