// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
//
// Derived from CI_HEAP.c, https://github.com/makselab/Collective-Influence, distributed under the
// Apache License 2.0 (see network_dismantling/CI/LICENSE). Written again in C++: the algorithm and
// its output are the same.
#include "collective_influence.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

#include "components.hpp"

namespace ndbench {

namespace {

/// The network without self-loops, parallel edges and removed nodes. Neighbors are sorted.
class RemainingNetwork {
public:
    explicit RemainingNetwork(const Graph& graph) : degree_(graph.num_nodes()) {
        offsets_.reserve(graph.num_nodes() + 1);
        offsets_.push_back(0);
        std::vector<Node> neighbors;
        for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
            const auto all = graph.neighbors(static_cast<Node>(node));
            neighbors.assign(all.begin(), all.end());
            std::ranges::sort(neighbors);
            const auto repeated = std::ranges::unique(neighbors);
            neighbors.erase(repeated.begin(), repeated.end());
            std::erase(neighbors, static_cast<Node>(node));
            targets_.insert(targets_.end(), neighbors.begin(), neighbors.end());
            offsets_.push_back(targets_.size());
            degree_[node] = static_cast<Node>(neighbors.size());
        }
    }

    [[nodiscard]] std::size_t num_nodes() const noexcept { return degree_.size(); }
    [[nodiscard]] std::int64_t degree(Node node) const noexcept { return degree_[node]; }
    [[nodiscard]] std::span<const Node> neighbors(Node node) const noexcept {
        return {targets_.data() + offsets_[node], static_cast<std::size_t>(degree_[node])};
    }

    /// Remove the node from the lists of its neighbors. Its own list is still available.
    void remove(Node node) {
        for (const Node neighbor : neighbors(node)) {
            const auto begin = targets_.begin() + static_cast<std::ptrdiff_t>(offsets_[neighbor]);
            const auto end = begin + degree_[neighbor];
            // They must remain sorted: the order of the visits decides which node comes first in the
            // heap, among those with the same influence
            std::copy(std::lower_bound(begin, end, node) + 1, end, std::lower_bound(begin, end, node));
            --degree_[neighbor];
        }
    }

private:
    std::vector<std::size_t> offsets_;
    std::vector<Node> targets_;
    std::vector<Node> degree_;
};

/// Breadth-first visits up to a certain distance.
class BallExplorer {
public:
    explicit BallExplorer(std::size_t num_nodes) : last_visit_(num_nodes, 0) {}

    /// Nodes within a distance from the center, in order of visit. The center is the first.
    std::span<const Node> ball(const RemainingNetwork& network, Node center, int radius) {
        explore(network, center, radius);
        return visited_;
    }

    /// Nodes at a distance from the center.
    std::span<const Node> surface(const RemainingNetwork& network, Node center, int radius) {
        const std::size_t begin = explore(network, center, radius);
        return std::span(visited_).subspan(begin);
    }

private:
    /// Return the position of the first node at the maximum distance.
    std::size_t explore(const RemainingNetwork& network, Node center, int radius) {
        ++visit_;
        visited_.assign(1, center);
        last_visit_[center] = visit_;
        std::size_t begin = 0;
        for (int distance = 0; distance < radius; ++distance) {
            const std::size_t end = visited_.size();
            for (; begin < end; ++begin) {
                for (const Node neighbor : network.neighbors(visited_[begin])) {
                    if (last_visit_[neighbor] != visit_) {
                        last_visit_[neighbor] = visit_;
                        visited_.push_back(neighbor);
                    }
                }
            }
        }
        return begin;
    }

    std::vector<Node> visited_;
    std::vector<std::uint64_t> last_visit_;
    std::uint64_t visit_ = 0;
};

/// Influence of the nodes, kept up to date while they are removed.
class Influence {
public:
    Influence(const Graph& graph, int l)
        : network_(graph), l_(l), explorer_(graph.num_nodes()), on_surface_(graph.num_nodes()) {
        for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
            // Every node adds its term to the others: at the end, all the sums are complete
            add_to_surface(static_cast<Node>(node), 1);
        }
    }

    [[nodiscard]] const RemainingNetwork& network() const noexcept { return network_; }

    [[nodiscard]] std::int64_t of(Node node) const noexcept {
        const std::int64_t degree = network_.degree(node);
        return degree <= 1 ? 0 : (degree - 1) * on_surface_[node];
    }

    /// Remove a node.
    ///
    /// A sum changes if a node on the surface loses an edge, or if it is no longer at the same
    /// distance. In the second case the path between the two passed through the removed node: one
    /// of them is not farther than l / 2 from it. It is then enough to visit the nodes that are so
    /// close, before and after the removal, instead of all those whose influence changes.
    void remove(Node node) {
        const auto ball = explorer_.ball(network_, node, std::max(1, l_ / 2));
        close_.assign(ball.begin(), ball.end());
        for (const Node close : close_) {
            add_to_surface(close, -1);
        }
        network_.remove(node);
        close_sums_.clear();
        for (const Node close : close_) {
            close_sums_.push_back(close == node ? 0 : add_to_surface(close, 1));
        }
        for (std::size_t i = 0; i < close_.size(); ++i) {
            on_surface_[close_[i]] = close_sums_[i];
        }
    }

private:
    /// Add the term of a node to the sums of those at distance l, or subtract it. Return its sum.
    std::int64_t add_to_surface(Node node, std::int64_t sign) {
        const std::int64_t term = network_.degree(node) - 1;
        if (term <= 0) {
            // Nothing to add. The sum is not needed: the influence is 0, and the degree never
            // increases
            return 0;
        }

        std::int64_t sum = 0;
        for (const Node other : explorer_.surface(network_, node, l_)) {
            on_surface_[other] += sign * term;
            sum += network_.degree(other) - 1;
        }
        return sum;
    }

    RemainingNetwork network_;
    int l_;
    BallExplorer explorer_;
    std::vector<std::int64_t> on_surface_;  // Sum of (degree - 1) for the nodes at distance l
    std::vector<Node> close_;
    std::vector<std::int64_t> close_sums_;
};

/// Binary heap of the nodes by influence.
///
/// The standard heaps cannot be used: which node is the first among those with the same influence
/// depends on every swap, that must be the same as in the code of the authors.
class NodeHeap {
public:
    NodeHeap(const Influence& influence, std::size_t num_nodes)
        : entries_(num_nodes), position_(num_nodes) {
        for (std::size_t i = 0; i < num_nodes; ++i) {
            const auto node = static_cast<Node>(i);
            entries_[i] = {influence.of(node), node};
            position_[i] = i;
        }
        for (std::size_t i = (num_nodes + 1) / 2; i > 0; --i) {
            sift_down(i - 1);
        }
    }

    Node pop() {
        const Node first = entries_.front().node;
        entries_.front() = entries_.back();
        position_[entries_.front().node] = 0;
        entries_.pop_back();
        sift_down(0);

        return first;
    }

    /// Change the influence of a node.
    ///
    /// It can increase, when some nodes become more distant, but the node is only moved down: it
    /// may be chosen later than it should. This is also what the code of the authors does.
    void update(Node node, std::int64_t influence) {
        entries_[position_[node]].influence = influence;
        sift_down(position_[node]);
    }

private:
    struct Entry {
        std::int64_t influence;
        Node node;
    };

    void sift_down(std::size_t position) {
        while (true) {
            const std::size_t left = 2 * position + 1;
            std::size_t highest = position;
            for (const std::size_t child : {left, left + 1}) {
                if (child < entries_.size() &&
                    entries_[child].influence > entries_[highest].influence) {
                    highest = child;
                }
            }
            if (highest == position) {
                return;
            }
            std::swap(entries_[position], entries_[highest]);
            position_[entries_[position].node] = position;
            position_[entries_[highest].node] = highest;
            position = highest;
        }
    }

    std::vector<Entry> entries_;
    std::vector<std::size_t> position_;
};

/// Connected components to which nodes are only added.
class MergingComponents {
public:
    /// @param is_present Whether each node is already in the network.
    MergingComponents(const Graph& graph, std::vector<bool> is_present)
        : graph_(&graph), is_present_(std::move(is_present)), parent_(graph.num_nodes()) {
        std::iota(parent_.begin(), parent_.end(), 0);
        for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
            if (is_present_[node]) {
                join_neighbors(static_cast<Node>(node));
            }
        }
    }

    void add(Node node) {
        is_present_[node] = true;
        join_neighbors(node);
    }

    /// Count the components next to a node.
    std::size_t count_around(Node node) {
        around_.clear();
        for (const Node neighbor : graph_->neighbors(node)) {
            if (is_present_[neighbor]) {
                around_.push_back(find(neighbor));
            }
        }
        std::ranges::sort(around_);
        return static_cast<std::size_t>(std::ranges::unique(around_).begin() - around_.begin());
    }

private:
    Node find(Node node) {
        while (parent_[node] != node) {
            parent_[node] = parent_[parent_[node]];
            node = parent_[node];
        }
        return node;
    }

    void join_neighbors(Node node) {
        for (const Node neighbor : graph_->neighbors(node)) {
            if (is_present_[neighbor]) {
                parent_[find(neighbor)] = find(node);
            }
        }
    }

    const Graph* graph_;
    std::vector<bool> is_present_;
    std::vector<Node> parent_;
    std::vector<Node> around_;
};

/// Put all the nodes back, and return them from the last one to the first.
std::vector<std::int64_t> sort_by_reinsertion(const Graph& graph, const std::vector<Node>& removed) {
    std::vector<bool> is_present(graph.num_nodes(), true);
    for (const Node node : removed) {
        is_present[node] = false;
    }
    MergingComponents components(graph, is_present);

    // In large networks, more than one node is put back before counting the components again
    const std::size_t step = graph.num_nodes() <= 1000 ? 1 : graph.num_nodes() / 1000;
    // From the last one: it is the first to be put back, among those that join as many components
    std::vector<Node> missing(removed.rbegin(), removed.rend());
    std::vector<std::pair<std::size_t, Node>> candidates;
    std::vector<std::int64_t> order;
    while (!missing.empty()) {
        candidates.clear();
        for (const Node node : missing) {
            candidates.emplace_back(components.count_around(node), node);
        }
        std::ranges::stable_sort(candidates, {}, &std::pair<std::size_t, Node>::first);

        // The next count is when the number of missing nodes is a multiple of the step
        const std::size_t num_added = (missing.size() - 1) % step + 1;
        for (const auto& [count, node] : std::span(candidates).first(num_added)) {
            components.add(node);
            is_present[node] = true;
            order.push_back(node);
        }
        std::erase_if(missing, [&](Node node) { return is_present[node]; });
    }
    std::ranges::reverse(order);
    return order;
}

}  // namespace

std::vector<std::int64_t> collective_influence(const Graph& graph, int l,
                                               std::int64_t stop_condition) {
    if (l < 0) {
        throw std::invalid_argument("l cannot be negative");
    }

    Influence influence(graph, l);
    NodeHeap heap(influence, graph.num_nodes());
    Components components(graph);
    BallExplorer explorer(graph.num_nodes());
    std::vector<Node> removed;
    while (components.lcc_size() > stop_condition && removed.size() < graph.num_nodes()) {
        const Node node = heap.pop();
        components.remove(node);
        influence.remove(node);
        removed.push_back(node);
        for (const Node other : explorer.ball(influence.network(), node, l + 1).subspan(1)) {
            heap.update(other, influence.of(other));
        }
    }
    return sort_by_reinsertion(graph, removed);
}

}  // namespace ndbench
