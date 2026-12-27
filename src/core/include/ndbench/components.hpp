// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <utility>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Label of a connected component. Labels are never reused.
using Label = std::int32_t;

/// Connected components of a graph whose nodes are removed one at a time.
///
/// The searches that start from the neighbours of the removed node advance together, one edge
/// each, and stop when only one is left: its fragment, usually the largest, is not visited to the
/// end and keeps the label of the component. The cost of a removal thus depends on the smaller
/// fragments, not on the size of the network. Removed nodes do not belong to any component.
class Components {
public:
    /// A component detached by the last removal.
    struct Fragment {
        Label label;
        std::span<const Node> nodes;
    };

    static constexpr Label removed = -1;

    /// The graph is not copied, and must outlive this object.
    explicit Components(const Graph& graph);

    /// Remove a node.
    ///
    /// @throws std::invalid_argument If the node does not exist or was already removed.
    void remove(Node node);

    /// Label of the component of a node, or `removed`.
    [[nodiscard]] Label label(Node node) const noexcept { return labels_[node]; }
    [[nodiscard]] std::int64_t size(Label label) const noexcept { return sizes_[label]; }
    [[nodiscard]] std::size_t num_nodes() const noexcept { return labels_.size(); }
    [[nodiscard]] std::size_t num_labels() const noexcept { return sizes_.size(); }

    /// Size of the largest and of the second largest component, 0 if there is none.
    [[nodiscard]] std::int64_t lcc_size() const noexcept { return lcc_size_; }
    [[nodiscard]] std::int64_t slcc_size() const noexcept { return slcc_size_; }

    /// Whether a node belongs to a largest component: there may be several, of the same size.
    [[nodiscard]] bool in_lcc(Node node) const noexcept {
        return labels_[node] != removed && sizes_[labels_[node]] == lcc_size_;
    }

    /// Components detached by the last removal, without the one that kept the label. Valid until
    /// the next removal.
    [[nodiscard]] std::vector<Fragment> fragments() const;

private:
    /// Searches that have met, seen as one. Its nodes are two linked lists (through `next_`):
    /// the ones already expanded, and the ones to expand.
    struct Search {
        Node done_head, done_tail;
        Node todo_head, todo_tail;
        std::size_t parent;  // Union-find: itself if it was not merged nor detached
    };

    struct Detached {
        Label label;
        std::size_t begin, end;  // In detached_nodes_
    };

    void label_all();
    void start_searches(Node removed_node);
    [[nodiscard]] std::size_t find(std::size_t search) noexcept;
    /// Merge search `b` into `a`.
    void merge(std::size_t a, std::size_t b) noexcept;
    void reach(Node node, std::size_t search) noexcept;
    /// Follow one edge.
    void advance(std::size_t search);
    /// Give a new label to the nodes of an exhausted search. Return their number.
    std::int64_t detach(const Search& search);
    void set_size(Label label, std::int64_t size);
    void update_largest();

    const Graph* graph_;

    std::vector<Label> labels_;
    std::vector<std::int64_t> sizes_;
    // Entries are dropped lazily, when their size is not the current one
    std::priority_queue<std::pair<std::int64_t, Label>> by_size_;
    std::int64_t lcc_size_ = 0;
    std::int64_t slcc_size_ = 0;

    // State of the searches. A node was reached in the current removal if its owner is not lower
    // than `first_owner_`, thus the array is never cleared.
    std::vector<Search> searches_;
    std::vector<std::size_t> active_;
    std::vector<std::int64_t> owner_;
    std::int64_t first_owner_ = 0;
    std::vector<Node> next_;
    std::vector<std::size_t> next_edge_;

    std::vector<Node> detached_nodes_;
    std::vector<Detached> detached_;
};

}  // namespace ndbench
