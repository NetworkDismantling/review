// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
//
// Derived from TAbyTwoCoreV01.cpp, by Pan Zhang and Hai-Jun Zhou (see LICENSE and
// original/TAbyTwoCoreV01.cpp). Written again: the algorithm and its output are the same.
#include "core_hd.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

#include "random.hpp"

namespace ndbench {

namespace {

/// The network without self-loops and parallel edges. The neighbors keep their order.
class SimpleNetwork {
public:
    explicit SimpleNetwork(const Graph& graph) {
        const auto num_nodes = static_cast<Node>(graph.num_nodes());
        offsets_.reserve(graph.num_nodes() + 1);
        offsets_.push_back(0);
        std::vector<Node> last_source(graph.num_nodes(), -1);
        for (Node node = 0; node < num_nodes; ++node) {
            last_source[node] = node;
            for (const Node neighbor : graph.neighbors(node)) {
                if (last_source[neighbor] == node) continue;
                last_source[neighbor] = node;
                targets_.push_back(neighbor);
            }
            offsets_.push_back(targets_.size());
        }
    }

    [[nodiscard]] Node num_nodes() const noexcept { return static_cast<Node>(offsets_.size() - 1); }
    [[nodiscard]] std::span<const Node> neighbors(Node node) const noexcept {
        return {targets_.data() + offsets_[node], targets_.data() + offsets_[node + 1]};
    }

private:
    std::vector<std::size_t> offsets_;
    std::vector<Node> targets_;
};

/// The generator with the seed of the authors, after the numbers that they discard.
RandomGenerator random_generator() {
    static const RandomGenerator generator = [] {
        RandomGenerator warmed_up(93276792);
        for (int i = 0; i < 14'000'000; ++i) warmed_up.uniform();
        return warmed_up;
    }();
    return generator;
}

/// The nodes with at least two neighbors among themselves.
class TwoCore {
public:
    explicit TwoCore(const SimpleNetwork& network)
        : network_(network), degree_(network.num_nodes()), contains_(network.num_nodes(), true) {
        for (Node node = 0; node < network.num_nodes(); ++node) {
            degree_[node] = static_cast<Node>(network.neighbors(node).size());
        }
        for (Node node = 0; node < network.num_nodes(); ++node) {
            if (contains_[node] && degree_[node] <= 1) remove(node);
        }
    }

    [[nodiscard]] bool contains(Node node) const noexcept { return contains_[node]; }
    [[nodiscard]] Node degree(Node node) const noexcept { return degree_[node]; }

    /// Remove a node, and all those that no longer have two neighbors.
    void remove(Node node) {
        contains_[node] = false;
        leaving_.assign(1, node);
        while (!leaving_.empty()) {
            const Node source = leaving_.back();
            leaving_.pop_back();
            for (const Node neighbor : network_.neighbors(source)) {
                --degree_[neighbor];
                if (degree_[neighbor] <= 1 && contains_[neighbor]) {
                    contains_[neighbor] = false;
                    leaving_.push_back(neighbor);
                }
            }
        }
    }

private:
    const SimpleNetwork& network_;
    std::vector<Node> degree_;
    std::vector<bool> contains_;
    std::vector<Node> leaving_;
};

/// Remove the nodes with the highest degree in the 2-core, until there are no more cycles.
void remove_cycles(const SimpleNetwork& network, std::vector<std::int64_t>& removed) {
    TwoCore core(network);
    RandomGenerator random = random_generator();

    // The order of these nodes decides which one is chosen: it must change as in the original code
    std::vector<Node> nodes;
    for (Node node = 0; node < network.num_nodes(); ++node) {
        if (core.contains(node)) nodes.push_back(node);
    }
    std::vector<Node> candidates;
    while (true) {
        // The highest degree always decreases: there are no more visits than distinct degrees
        Node highest_degree = 0;
        candidates.clear();
        for (std::size_t i = nodes.size(); i-- > 0;) {
            const Node node = nodes[i];
            if (!core.contains(node)) {
                nodes[i] = nodes.back();
                nodes.pop_back();
                continue;
            }
            if (core.degree(node) > highest_degree) {
                highest_degree = core.degree(node);
                candidates.clear();
            }
            if (core.degree(node) == highest_degree) candidates.push_back(node);
        }
        if (candidates.empty()) return;

        while (!candidates.empty()) {
            const auto position =
                static_cast<std::size_t>(static_cast<double>(candidates.size()) * random.uniform());
            const Node node = candidates[position];
            candidates[position] = candidates.back();
            candidates.pop_back();
            if (core.contains(node) && core.degree(node) == highest_degree) {
                core.remove(node);
                removed.push_back(node);
            }
        }
    }
}

/// Break the trees of a forest that are larger than the target.
class TreeBreaker {
public:
    TreeBreaker(const SimpleNetwork& network, const std::vector<std::int64_t>& removed)
        : network_(network),
          is_removed_(network.num_nodes(), false),
          last_visit_(network.num_nodes(), 0),
          num_missing_(network.num_nodes(), 0),
          branch_size_(network.num_nodes(), 0) {
        for (const std::int64_t node : removed) is_removed_[node] = true;
    }

    void run(std::int64_t max_component_size, std::vector<std::int64_t>& removed) {
        std::vector<bool> is_done(network_.num_nodes(), false);
        for (Node start = 0; start < network_.num_nodes(); ++start) {
            while (!is_removed_[start] && !is_done[start]) {
                visit_tree(start);
                if (static_cast<std::int64_t>(tree_.size()) <= max_component_size) {
                    for (const Node node : tree_) is_done[node] = true;
                } else {
                    const Node node = best_node();
                    is_removed_[node] = true;
                    removed.push_back(node);
                }
            }
        }
    }

private:
    /// List the nodes of a tree, in breadth-first order.
    void visit_tree(Node start) {
        ++visit_;
        last_visit_[start] = visit_;
        tree_.assign(1, start);
        for (std::size_t i = 0; i < tree_.size(); ++i) {
            for (const Node neighbor : network_.neighbors(tree_[i])) {
                if (is_removed_[neighbor] || last_visit_[neighbor] == visit_) continue;
                last_visit_[neighbor] = visit_;
                tree_.push_back(neighbor);
            }
        }
    }

    /// The node of the current tree whose removal leaves the smallest components.
    ///
    /// The tree is visited from the leaves inwards. All the branches of a node but one are known
    /// when it is reached, and that one has all the other nodes. The first of the best nodes is
    /// chosen, as in the original code.
    Node best_node() {
        const auto tree_size = static_cast<std::int64_t>(tree_.size());
        if (tree_size == 1) return tree_.front();

        order_.clear();
        for (const Node node : tree_) {
            // Neighbors whose branch is not known yet
            num_missing_[node] = static_cast<Node>(std::ranges::count_if(
                network_.neighbors(node), [&](Node neighbor) { return !is_removed_[neighbor]; }));
            branch_size_[node] = 0;
            if (num_missing_[node] == 1) order_.push_back(node);
        }

        Node best = order_.front();
        std::int64_t smallest = tree_size;
        for (std::size_t i = 0; i < order_.size(); ++i) {
            const Node node = order_[i];
            std::int64_t largest_branch = 0;
            std::int64_t size = 1;  // Of the node with its known branches
            for (const Node neighbor : network_.neighbors(node)) {
                if (is_removed_[neighbor]) continue;
                largest_branch = std::max(largest_branch, branch_size_[neighbor]);
                size += branch_size_[neighbor];
                // The neighbor is reached when only one of its branches is missing
                if (branch_size_[neighbor] == 0 && --num_missing_[neighbor] == 1) {
                    order_.push_back(neighbor);
                }
            }
            largest_branch = std::max(largest_branch, tree_size - size);
            branch_size_[node] = size;
            if (largest_branch < smallest) {
                smallest = largest_branch;
                best = node;
            }
        }
        return best;
    }

    const SimpleNetwork& network_;
    std::vector<bool> is_removed_;
    std::vector<Node> tree_;
    std::vector<std::int64_t> last_visit_;
    std::int64_t visit_ = 0;

    std::vector<Node> order_;
    std::vector<Node> num_missing_;
    std::vector<std::int64_t> branch_size_;  // 0 if the node was not reached yet
};

}  // namespace

std::vector<std::int64_t> core_hd(const Graph& graph, std::int64_t max_component_size) {
    const SimpleNetwork network(graph);
    std::vector<std::int64_t> removed;
    remove_cycles(network, removed);
    TreeBreaker(network, removed).run(max_component_size, removed);

    return removed;
}

}  // namespace ndbench
