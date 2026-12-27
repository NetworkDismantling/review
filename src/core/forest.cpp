// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <ndbench/forest.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace ndbench {

namespace {

constexpr Node no_node = -1;

class TreeBreaker {
public:
    TreeBreaker(const Graph& graph, const std::vector<bool>& is_removed)
        : graph_(graph), is_removed_(is_removed), subtree_size_(graph.num_nodes(), 0) {
        for (std::size_t node = 0; node < subtree_size_.size(); ++node) {
            if (!is_removed_[node] && subtree_size_[node] == 0) {
                measure_tree(static_cast<Node>(node));
                push(static_cast<Node>(node));
            }
        }
    }

    std::vector<std::int64_t> run(std::int64_t max_component_size) {
        std::vector<std::int64_t> order;
        while (!trees_.empty() && -trees_.top().first > max_component_size) {
            const auto node = find_centroid(trees_.top().second, -trees_.top().first);
            trees_.pop();

            is_removed_[node] = true;
            order.push_back(node);
            for (const auto neighbor : graph_.neighbors(node)) {
                if (!is_removed_[neighbor]) {
                    push(neighbor);
                }
            }
        }

        for (std::size_t node = 0; node < is_removed_.size(); ++node) {
            if (!is_removed_[node]) {
                order.push_back(static_cast<std::int64_t>(node));
            }
        }
        return order;
    }

private:
    void push(Node node) { trees_.emplace(-subtree_size_[node], node); }

    /// Compute the size of the subtrees of the tree with this root. No recursion: trees are deep.
    void measure_tree(Node root) {
        std::vector<std::pair<Node, Node>> visit{{root, no_node}};  // With their parents
        subtree_size_[root] = 1;
        for (std::size_t i = 0; i < visit.size(); ++i) {
            const auto [node, parent] = visit[i];
            bool skipped_parent = false;
            for (const auto neighbor : graph_.neighbors(node)) {
                if (is_removed_[neighbor]) {
                    continue;
                }
                if (neighbor == parent && !skipped_parent) {
                    skipped_parent = true;
                    continue;
                }
                if (subtree_size_[neighbor] != 0) {
                    throw std::invalid_argument("the network is not a forest");
                }
                subtree_size_[neighbor] = 1;
                visit.emplace_back(neighbor, node);
            }
        }
        for (auto i = visit.size(); i-- > 1;) {
            const auto [node, parent] = visit[i];
            subtree_size_[parent] += subtree_size_[node];
        }
    }

    /// Move the root of the tree to its centroid, and return it.
    Node find_centroid(Node root, std::int64_t tree_size) {
        auto node = root;
        auto previous = no_node;
        while (true) {
            auto largest = std::pair{std::int64_t{0}, no_node};
            for (const auto neighbor : graph_.neighbors(node)) {
                if (neighbor != previous && !is_removed_[neighbor]) {
                    largest = std::max(largest, std::pair{subtree_size_[neighbor], neighbor});
                }
            }
            if (2 * largest.first <= tree_size) {
                return node;
            }

            // The subtree of the node, seen from the next root, has all but that branch
            subtree_size_[node] = tree_size - largest.first;
            previous = node;
            node = largest.second;
        }
    }

    const Graph& graph_;
    std::vector<bool> is_removed_;
    // Seen from the root of the tree, that is the node in `trees_`
    std::vector<std::int64_t> subtree_size_;
    /// Negative size and root of every tree. The largest comes first, then the lowest root.
    using Tree = std::pair<std::int64_t, Node>;
    std::priority_queue<Tree, std::vector<Tree>, std::greater<>> trees_;
};

}  // namespace

std::vector<std::int64_t> tree_breaking_order(const Graph& graph,
                                              const std::vector<bool>& is_removed,
                                              std::int64_t max_component_size) {
    return TreeBreaker(graph, is_removed).run(max_component_size);
}

}  // namespace ndbench
