// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include "rescoring.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <queue>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

#include <ndbench/components.hpp>
#include "metrics.hpp"

namespace ndbench {

namespace {

/// Relative difference between two scores that are considered equal.
///
/// The error on an eigenvector is that on the eigenvalue equation divided by the distance between
/// the first two eigenvalues, that can be small: for example, if a node joins two similar parts.
double tie_tolerance(NodeMetric metric) { return metric == NodeMetric::eigenvector ? 1e-7 : 1e-9; }

bool is_tie(double score, double best, double tolerance) { return score >= best * (1 - tolerance); }

/// A component with the scores of its nodes.
struct ScoredComponent {
    Subgraph graph;
    std::vector<double> scores;
    double priority = 0;    // The component with the highest one has the node to remove
    std::size_t best = 0;   // Node with the highest score

    [[nodiscard]] Node best_node() const { return graph.nodes[best]; }
};

/// Divide the nodes in connected components, without the removed one.
///
/// Scores are copied: they are a good starting point for the new ones.
std::vector<ScoredComponent> split(const Subgraph& graph, const std::vector<double>& scores,
                                   std::ptrdiff_t removed) {
    constexpr std::int32_t unknown = -1;
    std::vector<std::int32_t> component_of(graph.num_nodes(), unknown);
    std::vector<ScoredComponent> components;
    std::vector<Node> queue;
    for (std::size_t start = 0; start < graph.num_nodes(); ++start) {
        if (component_of[start] != unknown || static_cast<std::ptrdiff_t>(start) == removed) {
            continue;
        }
        const auto component = static_cast<std::int32_t>(components.size());
        components.emplace_back();
        component_of[start] = component;
        queue.assign(1, static_cast<Node>(start));
        for (std::size_t i = 0; i < queue.size(); ++i) {
            for (const Node neighbor : graph.neighbors(queue[i])) {
                if (component_of[neighbor] == unknown && neighbor != removed) {
                    component_of[neighbor] = component;
                    queue.push_back(neighbor);
                }
            }
        }
        components.back().graph.nodes.reserve(queue.size());
    }

    std::vector<Node> index(graph.num_nodes());
    for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
        if (static_cast<std::ptrdiff_t>(node) != removed) {
            auto& component = components[component_of[node]];
            index[node] = static_cast<Node>(component.graph.num_nodes());
            component.graph.nodes.push_back(graph.nodes[node]);
            component.scores.push_back(scores[node]);
        }
    }
    for (auto& component : components) {
        component.graph.offsets.reserve(component.graph.num_nodes() + 1);
        component.graph.offsets.push_back(0);
    }
    for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
        if (static_cast<std::ptrdiff_t>(node) != removed) {
            auto& component = components[component_of[node]].graph;
            for (const Node neighbor : graph.neighbors(node)) {
                if (neighbor != removed) {
                    component.targets.push_back(index[neighbor]);
                }
            }
            component.offsets.push_back(component.targets.size());
        }
    }
    return components;
}

void compute_scores(ScoredComponent& component, NodeMetric metric, int num_threads) {
    auto& scores = component.scores;
    double eigenvalue = 0;
    if (metric == NodeMetric::pagerank) {
        compute_pagerank(component.graph, scores);
    } else if (metric == NodeMetric::eigenvector) {
        eigenvalue = compute_eigenvector(component.graph, scores);
    } else {
        compute_betweenness(component.graph, scores, num_threads);
    }

    const double highest = *std::ranges::max_element(scores);
    const double tolerance = tie_tolerance(metric);
    const auto best = std::ranges::find_if(
        scores, [&](double score) { return is_tie(score, highest, tolerance); });
    component.best = static_cast<std::size_t>(best - scores.begin());
    component.priority = metric == NodeMetric::eigenvector ? eigenvalue : highest;
}

/// Components sorted by priority, with their sizes.
class ComponentQueue {
public:
    /// @param tolerance Relative difference between two priorities that are considered equal.
    explicit ComponentQueue(double tolerance) : tolerance_(tolerance) {}

    void push(ScoredComponent&& component) {
        sizes_.insert(component.graph.num_nodes());
        components_.push_back(std::move(component));
        std::ranges::push_heap(components_, has_lower_priority);
    }

    /// Remove and return the component with the highest priority. Among those that are equal, the
    /// one whose best node comes first.
    ScoredComponent pop() {
        std::vector<ScoredComponent> equal;
        do {
            std::ranges::pop_heap(components_, has_lower_priority);
            equal.push_back(std::move(components_.back()));
            components_.pop_back();
        } while (!components_.empty() &&
                 is_tie(components_.front().priority, equal.front().priority, tolerance_));

        const auto first = std::ranges::min_element(equal, {}, &ScoredComponent::best_node);
        std::swap(*first, equal.back());
        ScoredComponent chosen = std::move(equal.back());
        equal.pop_back();
        for (auto& component : equal) {
            components_.push_back(std::move(component));
            std::ranges::push_heap(components_, has_lower_priority);
        }
        sizes_.erase(sizes_.find(chosen.graph.num_nodes()));

        return chosen;
    }

    [[nodiscard]] bool empty() const { return components_.empty(); }
    [[nodiscard]] std::size_t largest_size() const { return empty() ? 0 : *sizes_.rbegin(); }

private:
    static bool has_lower_priority(const ScoredComponent& a, const ScoredComponent& b) {
        return a.priority < b.priority;
    }

    double tolerance_;
    std::vector<ScoredComponent> components_;
    std::multiset<std::size_t> sizes_;
};

/// The degrees that change are only those of the neighbors.
std::vector<std::int64_t> remove_by_degree(const Graph& graph, std::int64_t stop_condition) {
    // Entries are dropped lazily, when the degree is not the current one
    using Entry = std::pair<std::int64_t, Node>;  // Degree and node, with the sign changed
    std::priority_queue<Entry> queue;
    std::vector<std::int64_t> degree(graph.num_nodes());
    for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
        degree[node] = static_cast<std::int64_t>(graph.neighbors(static_cast<Node>(node)).size());
        queue.emplace(degree[node], -static_cast<Node>(node));
    }

    Components components(graph);
    std::vector<std::int64_t> removed;
    while (components.lcc_size() > stop_condition && !queue.empty()) {
        const auto [entry_degree, negative_node] = queue.top();
        const Node node = -negative_node;
        queue.pop();
        if (components.label(node) == Components::removed || entry_degree != degree[node]) {
            continue;
        }
        components.remove(node);
        removed.push_back(node);
        for (const Node neighbor : graph.neighbors(node)) {
            if (components.label(neighbor) != Components::removed) {
                queue.emplace(--degree[neighbor], -neighbor);
            }
        }
    }
    return removed;
}

Subgraph whole_network(const Graph& graph) {
    Subgraph copy;
    copy.nodes.resize(graph.num_nodes());
    std::iota(copy.nodes.begin(), copy.nodes.end(), 0);
    copy.offsets.reserve(graph.num_nodes() + 1);
    copy.offsets.push_back(0);
    copy.targets.reserve(2 * graph.num_edges());
    for (const Node node : copy.nodes) {
        const auto neighbors = graph.neighbors(node);
        copy.targets.insert(copy.targets.end(), neighbors.begin(), neighbors.end());
        copy.offsets.push_back(copy.targets.size());
    }
    return copy;
}

}  // namespace

std::vector<std::int64_t> rescored_removals(const Graph& graph, NodeMetric metric,
                                            std::int64_t stop_condition, int num_threads) {
    if (num_threads < 1) {
        throw std::invalid_argument("at least one thread is needed");
    }
    if (metric == NodeMetric::degree) {
        return remove_by_degree(graph, stop_condition);
    }

    ComponentQueue queue(tie_tolerance(metric));
    const auto push_all = [&](std::vector<ScoredComponent>&& components) {
        for (auto& component : components) {
            compute_scores(component, metric, num_threads);
            queue.push(std::move(component));
        }
    };
    push_all(split(whole_network(graph), std::vector<double>(graph.num_nodes(), 1), -1));

    std::vector<std::int64_t> removed;
    while (static_cast<std::int64_t>(queue.largest_size()) > stop_condition && !queue.empty()) {
        const ScoredComponent component = queue.pop();
        removed.push_back(component.best_node());
        push_all(split(component.graph, component.scores, static_cast<std::ptrdiff_t>(component.best)));
    }
    return removed;
}

}  // namespace ndbench
