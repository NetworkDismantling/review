// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include "exact_search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ndbench {

namespace {

/// Nodes as the bits of a few integers: much faster than lists for so few nodes.
template <std::size_t Words>
class NodeSet {
public:
    [[nodiscard]] bool contains(int node) const { return words_[node / 64] >> (node % 64) & 1; }
    void insert(int node) { words_[node / 64] |= std::uint64_t{1} << (node % 64); }
    void erase(int node) { words_[node / 64] &= ~(std::uint64_t{1} << (node % 64)); }

    [[nodiscard]] int size() const {
        int size = 0;
        for (const auto word : words_) {
            size += std::popcount(word);
        }
        return size;
    }
    [[nodiscard]] bool empty() const {
        return std::ranges::all_of(words_, [](auto word) { return word == 0; });
    }
    /// The set must not be empty.
    [[nodiscard]] int first() const {
        std::size_t i = 0;
        while (words_[i] == 0) {
            ++i;
        }
        return static_cast<int>(64 * i) + std::countr_zero(words_[i]);
    }
    int pop_first() {
        const int node = first();
        erase(node);
        return node;
    }

    NodeSet& operator|=(const NodeSet& other) {
        for (std::size_t i = 0; i < Words; ++i) {
            words_[i] |= other.words_[i];
        }
        return *this;
    }
    NodeSet& operator&=(const NodeSet& other) {
        for (std::size_t i = 0; i < Words; ++i) {
            words_[i] &= other.words_[i];
        }
        return *this;
    }
    NodeSet& operator-=(const NodeSet& other) {
        for (std::size_t i = 0; i < Words; ++i) {
            words_[i] &= ~other.words_[i];
        }
        return *this;
    }
    friend NodeSet operator&(NodeSet a, const NodeSet& b) { return a &= b; }
    friend NodeSet operator-(NodeSet a, const NodeSet& b) { return a -= b; }

private:
    std::array<std::uint64_t, Words> words_{};
};

template <std::size_t Words>
class Search {
    using Nodes = NodeSet<Words>;

public:
    Search(const Graph& graph, int max_component_size, std::int64_t max_steps)
        : neighbors_(graph.num_nodes()), max_size_(max_component_size), max_steps_(max_steps) {
        for (std::size_t node = 0; node < neighbors_.size(); ++node) {
            all_.insert(static_cast<int>(node));
            for (const auto neighbor : graph.neighbors(static_cast<Node>(node))) {
                if (static_cast<std::size_t>(neighbor) != node) {
                    neighbors_[node].insert(neighbor);
                }
            }
        }
    }

    ExactSearch run() {
        for (int budget = 0;; ++budget) {
            const bool found = extend(all_, Nodes{}, budget);
            if (steps_ > max_steps_) {
                return {budget, false, {}};
            }
            if (found) {
                return {budget, true, in_order()};
            }
        }
    }

private:
    /// Connected component of a node, among the given ones.
    [[nodiscard]] Nodes component(int node, const Nodes& among) const {
        Nodes found;
        found.insert(node);
        Nodes to_visit = found;
        while (!to_visit.empty()) {
            const Nodes reached = (neighbors_[to_visit.pop_first()] & among) - found;
            found |= reached;
            to_visit |= reached;
        }
        return found;
    }

    [[nodiscard]] int largest_component_size(Nodes nodes) const {
        int largest = 0;
        while (!nodes.empty()) {
            const Nodes found = component(nodes.first(), nodes);
            largest = std::max(largest, found.size());
            nodes -= found;
        }
        return largest;
    }

    /// The best node to have in a subset to branch on: one to keep, because it is not a choice, or
    /// the one with the highest degree, because its removal changes more.
    [[nodiscard]] int choose(Nodes candidates, const Nodes& component, const Nodes& kept) const {
        int best = -1;
        int best_score = -1;
        while (!candidates.empty()) {
            const int node = candidates.pop_first();
            const int score = (neighbors_[node] & component).size() +
                              (kept.contains(node) ? static_cast<int>(max_exact_nodes) : 0);
            if (score > best_score) {
                best = node;
                best_score = score;
            }
        }
        return best;
    }

    /// Connected subset of a component, just too large.
    [[nodiscard]] Nodes too_large_subset(const Nodes& component, const Nodes& kept) const {
        Nodes subset;
        Nodes border = component;
        for (int size = 0; size <= max_size_; ++size) {
            const int node = choose(border, component, kept);
            if (size == 0) {
                border = Nodes{};
            }
            subset.insert(node);
            border |= neighbors_[node] & component;
            border -= subset;
        }
        return subset;
    }

    /// Look for a solution with `budget` more nodes at most, that does not remove those in `kept`.
    /// It is left in `removed_`.
    bool extend(Nodes left, Nodes kept, int budget) {
        if (++steps_ > max_steps_ || largest_component_size(kept) > max_size_) {
            return false;
        }

        // Disjoint subsets that are too large: each needs a removal of its own
        std::optional<Nodes> fewest_choices;
        int num_subsets = 0;
        for (Nodes nodes = left; !nodes.empty();) {
            const Nodes found = component(nodes.first(), nodes);
            if (found.size() <= max_size_) {
                nodes -= found;
                continue;
            }
            if (++num_subsets > budget) {
                return false;
            }
            const Nodes subset = too_large_subset(found, kept);
            const Nodes choices = subset - kept;
            if (!fewest_choices || choices.size() < fewest_choices->size()) {
                fewest_choices = choices;
            }
            nodes -= subset;
        }
        if (!fewest_choices) {
            return true;
        }

        std::vector<std::pair<int, int>> choices;
        while (!fewest_choices->empty()) {
            const int node = fewest_choices->pop_first();
            choices.emplace_back(-(neighbors_[node] & left).size(), node);
        }
        std::ranges::sort(choices);
        for (const auto& [_, node] : choices) {
            left.erase(node);
            removed_.push_back(node);
            if (extend(left, kept, budget - 1)) {
                return true;
            }
            removed_.pop_back();
            left.insert(node);
            kept.insert(node);
        }
        return false;
    }

    [[nodiscard]] std::vector<std::int64_t> in_order() const {
        std::vector<int> to_remove = removed_;
        std::ranges::sort(to_remove);
        std::vector<std::int64_t> order;
        Nodes left = all_;
        while (!to_remove.empty()) {
            const auto best = std::ranges::min_element(to_remove, {}, [&](int node) {
                Nodes without = left;
                without.erase(node);
                return largest_component_size(without);
            });
            left.erase(*best);
            order.push_back(*best);
            to_remove.erase(best);
        }
        return order;
    }

    std::vector<Nodes> neighbors_;
    Nodes all_;
    int max_size_;
    std::int64_t max_steps_;
    std::int64_t steps_ = 0;
    std::vector<int> removed_;
};

}  // namespace

ExactSearch exact_search(const Graph& graph, std::int64_t max_component_size,
                         std::int64_t max_steps) {
    const auto num_nodes = static_cast<std::int64_t>(graph.num_nodes());
    if (num_nodes > max_exact_nodes) {
        throw std::invalid_argument("the network has more than 256 nodes");
    }
    if (max_component_size < 1 || max_steps < 1) {
        throw std::invalid_argument("the target size and the number of steps must be positive");
    }
    // A component cannot be larger than the network
    const auto max_size = static_cast<int>(std::min(max_component_size, max_exact_nodes));

    return num_nodes <= 64 ? Search<1>(graph, max_size, max_steps).run()
                           : Search<max_exact_nodes / 64>(graph, max_size, max_steps).run();
}

}  // namespace ndbench
