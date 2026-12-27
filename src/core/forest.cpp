// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <ndbench/forest.hpp>

#include <cstddef>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace ndbench {

namespace {

struct Tree {
    std::int64_t size;
    Node root;

    /// In a priority queue the largest tree comes first, then the one with the lowest root.
    bool operator<(const Tree& other) const {
        return std::tie(size, other.root) < std::tie(other.size, root);
    }
};

/// Centroid decomposition. Each tree is visited again before it is broken: its parts have at most half of
/// its nodes, hence a node is visited a number of times that is logarithmic in the size of its tree.
class TreeBreaker {
public:
    TreeBreaker(const Graph& graph, const std::vector<bool>& is_removed, std::int64_t max_component_size)
        : graph_(graph),
          is_removed_(is_removed),
          max_component_size_(max_component_size),
          last_visit_(graph.num_nodes(), 0) {
        for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
            if (is_removed_[node] || last_visit_[node] != 0) continue;
            visit(static_cast<Node>(node));
            add_tree(static_cast<Node>(node), static_cast<std::int64_t>(visited_.size()));
        }
    }

    std::vector<std::int64_t> run() {
        std::vector<std::int64_t> order;
        while (!trees_.empty()) {
            const Node root = trees_.top().root;
            trees_.pop();
            visit(root);
            const Node centroid = split();
            is_removed_[centroid] = true;
            order.push_back(centroid);
        }

        for (std::size_t node = 0; node < is_removed_.size(); ++node) {
            if (!is_removed_[node]) order.push_back(static_cast<std::int64_t>(node));
        }
        return order;
    }

private:
    struct Visited {
        Node node;
        std::size_t parent;  // Its position in `visited_`. The root is its own parent
        std::int64_t subtree_size;
    };

    void add_tree(Node root, std::int64_t size) {
        if (size > max_component_size_) trees_.push({size, root});
    }

    /// List the nodes of a tree by their distance from the root.
    void visit(Node root) {
        ++num_visits_;
        visited_.assign(1, {root, 0, 1});
        last_visit_[root] = num_visits_;
        std::size_t num_arcs = 0;
        for (std::size_t i = 0; i < visited_.size(); ++i) {
            for (const Node neighbor : graph_.neighbors(visited_[i].node)) {
                if (is_removed_[neighbor]) continue;
                ++num_arcs;
                if (last_visit_[neighbor] == num_visits_) continue;
                last_visit_[neighbor] = num_visits_;
                visited_.push_back({neighbor, i, 1});
            }
        }
        // Every edge is seen from both its ends
        if (num_arcs != 2 * (visited_.size() - 1)) {
            throw std::invalid_argument("the network is not a forest");
        }
    }

    /// Find the centroid of the visited tree, and add the trees that its removal leaves.
    Node split() {
        // The subtrees with more than half of the nodes contain one another, and the smallest is that of the
        // centroid. It is the first to be found from the farthest nodes: the children come before the parents
        const auto tree_size = static_cast<std::int64_t>(visited_.size());
        std::size_t position = visited_.size() - 1;
        while (2 * visited_[position].subtree_size <= tree_size) {
            visited_[visited_[position].parent].subtree_size += visited_[position].subtree_size;
            --position;
        }

        const Visited& centroid = visited_[position];
        if (position != 0) {
            add_tree(visited_[centroid.parent].node, tree_size - centroid.subtree_size);
        }
        for (std::size_t i = position + 1; i < visited_.size() && visited_[i].parent <= position; ++i) {
            if (visited_[i].parent == position) add_tree(visited_[i].node, visited_[i].subtree_size);
        }
        return centroid.node;
    }

    const Graph& graph_;
    std::vector<bool> is_removed_;
    std::int64_t max_component_size_;
    std::priority_queue<Tree> trees_;  // Those that are too large

    std::vector<Visited> visited_;  // In the last visit
    std::vector<std::int64_t> last_visit_;  // Of each node
    std::int64_t num_visits_ = 0;
};

}  // namespace

std::vector<std::int64_t> tree_breaking_order(const Graph& graph,
                                              const std::vector<bool>& is_removed,
                                              std::int64_t max_component_size) {
    return TreeBreaker(graph, is_removed, max_component_size).run();
}

}  // namespace ndbench
