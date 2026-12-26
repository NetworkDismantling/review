// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include "dismantlers.hpp"

#include <algorithm>
#include <cstddef>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "components.hpp"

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
            lists_[components_.label(node_at(i))].positions.push_back(i);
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

    /// Add a component to the queue, with its first position.
    void push(Label label) {
        auto& [positions, next] = lists_[label];
        while (next < positions.size() && components_.label(node_at(positions[next])) != label) {
            ++next;
        }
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

}  // namespace

Removals lcc_threshold_dismantler(const Graph& graph, std::span<const std::int64_t> order,
                                  std::int64_t stop_condition) {
    Components components(graph);
    RemovalQueue queue(components, order);

    Removals removals;
    for (auto node = queue.next(); node >= 0; node = queue.next()) {
        const auto label = components.label(node);
        components.remove(node);

        removals.nodes.push_back(node);
        removals.lcc_sizes.push_back(components.lcc_size());
        removals.slcc_sizes.push_back(components.slcc_size());
        if (components.lcc_size() <= stop_condition) {
            break;
        }
        queue.update(label);
    }
    return removals;
}

}  // namespace ndbench
