// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include "reinsertion.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <ndbench/growing_components.hpp>

namespace ndbench {

namespace {

template <typename T>
using MinQueue = std::priority_queue<T, std::vector<T>, std::greater<>>;

/// Position of a node in the sequence of the removed ones. The lowest wins the ties.
using Rank = std::size_t;

/// Criteria based on the size of the component that a node would create.
///
/// That size never decreases, because components only grow. Hence the sizes in the queue are lower
/// bounds, and they are updated only when they come out first: if the first one is still exact, no
/// other node can create a smaller component.
std::vector<std::int64_t> reinsert_by_size(GrowingComponents& components,
                                           std::span<const std::int64_t> removed,
                                           std::int64_t max_component_size,
                                           bool ignore_sizes_up_to_lcc) {
    MinQueue<std::pair<std::int64_t, Rank>> by_size;
    for (Rank rank = 0; rank < removed.size(); ++rank) {
        by_size.emplace(components.join_of(static_cast<Node>(removed[rank])).size, rank);
    }
    // Nodes that would not make the LCC grow, if this is all that matters: they are equally good
    MinQueue<Rank> harmless;

    std::vector<std::int64_t> reinserted;
    while (reinserted.size() + 1 < removed.size()) {
        const std::int64_t harmless_size = ignore_sizes_up_to_lcc ? components.largest_size() : 0;
        while (!by_size.empty() && by_size.top().first <= harmless_size) {
            harmless.push(by_size.top().second);
            by_size.pop();
        }

        Rank rank = 0;
        std::int64_t known_size = harmless_size;
        if (!harmless.empty()) {
            rank = harmless.top();
            harmless.pop();
        } else if (!by_size.empty()) {
            std::tie(known_size, rank) = by_size.top();
            by_size.pop();
        } else {
            break;
        }

        const auto node = static_cast<Node>(removed[rank]);
        const std::int64_t size = components.join_of(node).size;
        if (size > max_component_size) continue;
        if (size > known_size) {
            by_size.emplace(size, rank);
            continue;
        }
        components.add(node);
        reinserted.push_back(removed[rank]);
    }

    return reinserted;
}

/// The number of components that a node would join may also decrease, when two of them merge. Hence
/// it is updated for all the nodes affected by a reinsertion: the neighbors of the new node, and
/// those of the components that were absorbed. A node next to two components that merge is next to
/// at least one that was absorbed.
std::vector<std::int64_t> reinsert_by_num_components(const Graph& graph,
                                                     GrowingComponents& components,
                                                     std::span<const std::int64_t> removed,
                                                     std::int64_t max_component_size) {
    constexpr std::int64_t excluded = -1;  // Present, or too large to be put back

    std::vector<std::int64_t> num_components(graph.num_nodes(), excluded);
    std::vector<Rank> rank_of(graph.num_nodes(), 0);
    // An entry is valid if its number is still that of the node
    MinQueue<std::pair<std::int64_t, Rank>> candidates;

    for (Rank rank = 0; rank < removed.size(); ++rank) {
        const auto node = static_cast<Node>(removed[rank]);
        rank_of[node] = rank;
        num_components[node] = components.join_of(node).num_components;
        candidates.emplace(num_components[node], rank);
    }

    std::vector<std::size_t> last_update(graph.num_nodes(), 0);
    std::vector<Node> changed;
    std::vector<std::int64_t> reinserted;
    while (reinserted.size() + 1 < removed.size() && !candidates.empty()) {
        const auto [known_number, rank] = candidates.top();
        candidates.pop();

        const auto node = static_cast<Node>(removed[rank]);
        if (known_number != num_components[node]) continue;
        num_components[node] = excluded;
        // It will never fit, because components only grow
        if (components.join_of(node).size > max_component_size) continue;

        changed.assign(1, node);
        components.add(node, [&changed](Node absorbed) { changed.push_back(absorbed); });
        reinserted.push_back(removed[rank]);

        for (const Node source : changed) {
            for (const Node neighbor : graph.neighbors(source)) {
                if (num_components[neighbor] == excluded) continue;
                if (last_update[neighbor] == reinserted.size()) continue;
                last_update[neighbor] = reinserted.size();

                const std::int64_t number = components.join_of(neighbor).num_components;
                if (number == num_components[neighbor]) continue;
                num_components[neighbor] = number;
                candidates.emplace(number, rank_of[neighbor]);
            }
        }
    }

    return reinserted;
}

}  // namespace

std::vector<std::int64_t> greedy_reinsertion(const Graph& graph,
                                             std::span<const std::int64_t> removed,
                                             std::int64_t max_component_size,
                                             ReinsertionCriterion criterion) {
    std::vector<bool> is_removed(graph.num_nodes(), false);
    for (const std::int64_t node : removed) {
        if (node < 0 || static_cast<std::size_t>(node) >= graph.num_nodes()) {
            throw std::invalid_argument("node " + std::to_string(node) + " does not exist");
        }
        if (is_removed[node]) {
            throw std::invalid_argument("node " + std::to_string(node) + " is repeated");
        }
        is_removed[node] = true;
    }

    GrowingComponents components(graph);
    for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
        if (!is_removed[node]) components.add(static_cast<Node>(node));
    }

    if (criterion == ReinsertionCriterion::fewest_components) {
        return reinsert_by_num_components(graph, components, removed, max_component_size);
    }
    return reinsert_by_size(components, removed, max_component_size,
                            criterion == ReinsertionCriterion::smallest_lcc);
}

}  // namespace ndbench
