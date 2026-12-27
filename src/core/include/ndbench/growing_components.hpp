// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Connected components of a graph whose nodes are added one at a time (union-find).
///
/// The opposite of `Components`. The graph is not copied, and must outlive this object.
class GrowingComponents {
public:
    /// What a missing node would join, and the size of the component that it would create.
    struct Join {
        std::int64_t num_components = 0;
        std::int64_t size = 1;
    };

    explicit GrowingComponents(const Graph& graph)
        : graph_(graph),
          present_(graph.num_nodes(), false),
          parent_(graph.num_nodes()),
          size_(graph.num_nodes(), 1),
          next_member_(graph.num_nodes()),
          last_visit_(graph.num_nodes(), 0) {
        std::iota(parent_.begin(), parent_.end(), Node{0});
        std::iota(next_member_.begin(), next_member_.end(), Node{0});
    }

    [[nodiscard]] std::int64_t largest_size() const noexcept { return largest_size_; }

    [[nodiscard]] Join join_of(Node node) {
        Join join;
        visit_joined(node, [&join](std::int64_t size) {
            ++join.num_components;
            join.size += size;
            return true;
        });
        return join;
    }

    /// Call on_component with the size of each component that a missing node would join, in the order
    /// of its neighbors, until it returns false.
    template <typename Callback>
    void visit_joined(Node node, Callback on_component) {
        ++visit_;
        for (const Node neighbor : graph_.neighbors(node)) {
            if (!present_[neighbor]) continue;

            const Node root = find(neighbor);
            if (last_visit_[root] == visit_) continue;
            last_visit_[root] = visit_;
            if (!on_component(size_[root])) return;
        }
    }

    void add(Node node) {
        add(node, [](Node) {});
    }

    /// Add a node, and call on_absorbed for all the nodes of the components that it joins, except
    /// for those of the largest one. Over a whole run, every node is absorbed O(log N) times.
    template <typename Callback>
    void add(Node node, Callback on_absorbed) {
        present_[node] = true;
        largest_size_ = std::max<std::int64_t>(largest_size_, 1);
        for (const Node neighbor : graph_.neighbors(node)) {
            if (present_[neighbor]) merge(node, neighbor, on_absorbed);
        }
    }

private:
    [[nodiscard]] Node find(Node node) noexcept {
        while (parent_[node] != node) {
            parent_[node] = parent_[parent_[node]];
            node = parent_[node];
        }
        return node;
    }

    template <typename Callback>
    void merge(Node a, Node b, Callback& on_absorbed) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (size_[a] < size_[b]) std::swap(a, b);

        Node member = b;
        do {
            on_absorbed(member);
            member = next_member_[member];
        } while (member != b);

        parent_[b] = a;
        size_[a] += size_[b];
        std::swap(next_member_[a], next_member_[b]);
        largest_size_ = std::max(largest_size_, size_[a]);
    }

    const Graph& graph_;
    std::vector<bool> present_;
    std::vector<Node> parent_;
    std::vector<std::int64_t> size_;  // Only that of the roots is up to date
    std::vector<Node> next_member_;   // The members of a component form a ring
    std::int64_t largest_size_ = 0;

    // Components already counted by the current call of visit_joined()
    std::vector<std::uint64_t> last_visit_;
    std::uint64_t visit_ = 0;
};

}  // namespace ndbench
