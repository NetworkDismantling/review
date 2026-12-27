// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <ndbench/dismantlers.hpp>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <ndbench/components.hpp>
#include <ndbench/forest.hpp>

namespace ndbench {

namespace {

/// First node, in the removal order, of the components of maximum size.
///
/// Every component has the sorted positions of its nodes. A component that loses a fragment keeps
/// its list: the positions that are no longer its own are skipped when they are met. Every
/// position is therefore read once per list, and is copied only when its fragment is detached.
class RemovalQueue {
public:
    RemovalQueue(const Components& components, std::span<const std::int64_t> order)
        : components_(components), order_(order), position_(order_positions(order)) {
        // Going through the order, the lists of the initial components are already sorted
        lists_.resize(components_.num_labels());
        for (std::size_t i = 0; i < order_.size(); ++i) {
            const auto label = components_.label(node_at(i));
            if (label != Components::removed) {
                lists_[label].positions.push_back(i);
            }
        }
        for (std::size_t label = 0; label < lists_.size(); ++label) {
            push(static_cast<Label>(label));
        }
    }

    /// Next node to remove, or -1 if the largest components have none in the order.
    [[nodiscard]] Node next() {
        // Entries are dropped lazily, when their size is not the current one
        while (!queue_.empty()) {
            const auto [size, negative_position, label] = queue_.top();
            if (size == components_.size(label)) {
                const bool is_largest = size == components_.lcc_size();
                return is_largest ? node_at(static_cast<std::size_t>(-negative_position)) : -1;
            }
            queue_.pop();
        }
        return -1;
    }

    /// First node, in the order, of a component, or -1.
    [[nodiscard]] Node first_in(Label label) {
        skip_lost_positions(label);
        const auto& [positions, next] = lists_[label];
        return next < positions.size() ? node_at(positions[next]) : -1;
    }

    /// Update the lists after the removal of a node from the component `label`.
    void update(Label label) {
        lists_.resize(components_.num_labels());
        for (const auto& fragment : components_.fragments()) {
            auto& positions = lists_[fragment.label].positions;
            for (const auto node : fragment.nodes) {
                if (position_[node] != not_in_order) {
                    positions.push_back(position_[node]);
                }
            }
            std::ranges::sort(positions);
            push(fragment.label);
        }
        push(label);
    }

private:
    static constexpr auto not_in_order = static_cast<std::size_t>(-1);

    /// Size of a component, position of its first node (negative: the lowest comes first), label.
    using Entry = std::tuple<std::int64_t, std::int64_t, Label>;

    struct PositionList {
        std::vector<std::size_t> positions;
        std::size_t next = 0;
    };

    [[nodiscard]] Node node_at(std::size_t position) const {
        return static_cast<Node>(order_[position]);
    }

    [[nodiscard]] std::vector<std::size_t> order_positions(
        std::span<const std::int64_t> order) const {
        std::vector<std::size_t> positions(components_.num_nodes(), not_in_order);
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto node = order[i];
            if (node < 0 || static_cast<std::size_t>(node) >= positions.size()) {
                throw std::invalid_argument("a node of the removal order does not exist");
            }
            if (positions[node] != not_in_order) {
                throw std::invalid_argument("a node is repeated in the removal order");
            }
            positions[node] = i;
        }
        return positions;
    }

    void skip_lost_positions(Label label) {
        auto& [positions, next] = lists_[label];
        while (next < positions.size() && components_.label(node_at(positions[next])) != label) {
            ++next;
        }
    }

    /// Add a component to the queue, with its first position.
    void push(Label label) {
        skip_lost_positions(label);
        const auto& [positions, next] = lists_[label];
        if (next < positions.size()) {
            queue_.emplace(components_.size(label), -static_cast<std::int64_t>(positions[next]),
                           label);
        }
    }

    const Components& components_;
    std::span<const std::int64_t> order_;
    std::vector<std::size_t> position_;
    std::vector<PositionList> lists_;
    std::priority_queue<Entry> queue_;
};

/// First node, in the removal order, of the largest component with the lowest node.
///
/// Unlike in `RemovalQueue`, the order does not decide among components of the same size.
class LargestComponentQueue {
public:
    LargestComponentQueue(const Components& components, std::span<const std::int64_t> order)
        : components_(components), by_index_order_(components.num_nodes()) {
        std::iota(by_index_order_.begin(), by_index_order_.end(), 0);
        by_index_.emplace(components, by_index_order_);
        by_order_.emplace(components, order);
    }

    // `by_index_` refers to a member
    LargestComponentQueue(const LargestComponentQueue&) = delete;
    LargestComponentQueue& operator=(const LargestComponentQueue&) = delete;

    /// Next node to remove, or -1 if there are no components.
    ///
    /// @throws std::invalid_argument If the order has no node of the component.
    [[nodiscard]] Node next() {
        const auto lowest = by_index_->next();
        if (lowest < 0) {
            return -1;
        }
        const auto node = by_order_->first_in(components_.label(lowest));
        if (node < 0) {
            throw std::invalid_argument("some nodes are missing from the removal order");
        }
        return node;
    }

    void update(Label label) {
        by_index_->update(label);
        by_order_->update(label);
    }

private:
    const Components& components_;
    std::vector<std::int64_t> by_index_order_;
    std::optional<RemovalQueue> by_index_;
    std::optional<RemovalQueue> by_order_;
};

/// The 2-core of a graph whose nodes are removed one at a time.
class TwoCore {
public:
    TwoCore(const Graph& graph, std::span<const std::int64_t> order)
        : graph_(graph), degree_(graph.num_nodes()), components_(graph) {
        std::vector<Node> outside;
        for (std::size_t node = 0; node < degree_.size(); ++node) {
            degree_[node] = graph.neighbors(static_cast<Node>(node)).size();
            if (degree_[node] < 2) {
                outside.push_back(static_cast<Node>(node));
            }
        }
        peel(std::move(outside));
        queue_.emplace(components_, order);
    }

    TwoCore(const TwoCore&) = delete;
    TwoCore& operator=(const TwoCore&) = delete;

    /// First node, in the order, of the largest component of the 2-core, or -1 if it is empty.
    [[nodiscard]] Node next() { return queue_->next(); }

    void remove(Node node) {
        degree_[node] = 0;
        peel({node});
    }

private:
    /// Remove the nodes, and those that are left with less than two neighbours. Once a node has
    /// degree 0 or 1 its component cannot be split, hence every step but the first is immediate.
    void peel(std::vector<Node> to_remove) {
        while (!to_remove.empty()) {
            const auto node = to_remove.back();
            to_remove.pop_back();

            const auto label = components_.label(node);
            components_.remove(node);
            if (queue_) {
                queue_->update(label);
            }
            for (const auto neighbor : graph_.neighbors(node)) {
                // Below two, it is already in the list or removed
                if (components_.label(neighbor) != Components::removed && degree_[neighbor] >= 2 &&
                    --degree_[neighbor] < 2) {
                    to_remove.push_back(neighbor);
                }
            }
        }
    }

    const Graph& graph_;
    std::vector<std::size_t> degree_;
    Components components_;
    std::optional<LargestComponentQueue> queue_;
};

/// Remove a node and record the sizes. Return whether the target was reached.
bool remove_and_record(Components& components, Node node, std::int64_t stop_condition,
                       Removals& removals) {
    components.remove(node);

    removals.nodes.push_back(node);
    removals.lcc_sizes.push_back(components.lcc_size());
    removals.slcc_sizes.push_back(components.slcc_size());
    return components.lcc_size() <= stop_condition;
}

}  // namespace

Removals lcc_threshold_dismantler(const Graph& graph, std::span<const std::int64_t> order,
                                  std::int64_t stop_condition) {
    Components components(graph);
    RemovalQueue queue(components, order);

    Removals removals;
    for (auto node = queue.next(); node >= 0; node = queue.next()) {
        const auto label = components.label(node);
        if (remove_and_record(components, node, stop_condition, removals)) {
            break;
        }
        queue.update(label);
    }
    return removals;
}

Removals two_core_threshold_dismantler(const Graph& graph, std::span<const std::int64_t> order,
                                       std::int64_t stop_condition) {
    Components components(graph);
    Removals removals;

    TwoCore two_core(graph, order);
    for (auto node = two_core.next(); node >= 0; node = two_core.next()) {
        if (remove_and_record(components, node, stop_condition, removals)) {
            return removals;
        }
        two_core.remove(node);
    }

    std::vector<bool> is_removed(graph.num_nodes(), false);
    for (const auto node : removals.nodes) {
        is_removed[node] = true;
    }
    const auto breaking_order = tree_breaking_order(graph, is_removed, stop_condition);
    LargestComponentQueue queue(components, breaking_order);
    for (auto node = queue.next(); node >= 0; node = queue.next()) {
        const auto label = components.label(node);
        if (remove_and_record(components, node, stop_condition, removals)) {
            break;
        }
        queue.update(label);
    }
    return removals;
}

}  // namespace ndbench
