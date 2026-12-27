// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
//
// Derived from the code of Pau Clusella, Peter Grassberger, Francisco J. Perez-Reche and Antonio Politi
// (see LICENSE and original/). Written again: the algorithm and its output are the same.
#include "explosive_immunization.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>

#include <ndbench/growing_components.hpp>

namespace ndbench {

namespace {

/// Neighbors with a higher effective degree do not count: they are likely to be removed anyway.
constexpr Node kHubDegree = 6;

/// Random nodes. The numbers are those that the original code gets from its version of rand().
class RandomNodes {
public:
    RandomNodes(std::size_t num_nodes, std::uint32_t seed)
        : num_nodes_(static_cast<Node>(num_nodes)), engine_(seed) {}

    Node next() { return static_cast<Node>(num_nodes_ * (static_cast<double>(draw()) / kMaximum)); }

    void discard(std::size_t number) {
        for (std::size_t i = 0; i < number; ++i) draw();
    }

private:
    static constexpr std::uint32_t kMaximum = 2147483647;

    /// A number lower than the maximum, that would give the node after the last one: with it, the
    /// original code reads out of its arrays.
    std::uint32_t draw() {
        while (true) {
            const auto number = static_cast<std::uint32_t>(engine_() >> 1);
            if (number != kMaximum) return number;
        }
    }

    Node num_nodes_;
    std::mt19937 engine_;
};

/// Number of neighbors of each node, without the leaves and the hubs.
///
/// Which nodes are hubs depends on the same quantity: it is computed until it does not change. As in
/// the original code, the updated values are used at once, and the first ones are compared with the
/// number of neighbors. It always ends: updating one node at a time, with links that count the same in both
/// directions, is a Hopfield network, whose energy can only decrease.
std::vector<Node> effective_degrees(const Graph& graph) {
    const Graph network = graph.simplified();
    const auto num_nodes = static_cast<Node>(network.num_nodes());
    std::vector<Node> degrees(network.num_nodes(), 0);
    std::vector<Node> previous(network.num_nodes());
    for (Node node = 0; node < num_nodes; ++node) {
        previous[node] = static_cast<Node>(network.neighbors(node).size());
    }

    bool has_changed = true;
    while (has_changed) {
        has_changed = false;
        for (Node node = 0; node < num_nodes; ++node) {
            degrees[node] =
                static_cast<Node>(std::ranges::count_if(network.neighbors(node), [&](Node neighbor) {
                    return degrees[neighbor] <= kHubDegree && network.neighbors(neighbor).size() > 1;
                }));
            has_changed |= degrees[node] != previous[node];
            previous[node] = degrees[node];
        }
    }
    return degrees;
}

/// The network while the nodes are added to it.
class Immunization {
public:
    Immunization(const Graph& graph, const std::vector<Node>& effective_degrees,
                 std::int64_t num_candidates, RandomNodes& random)
        : effective_degrees_(effective_degrees),
          num_candidates_(static_cast<std::size_t>(num_candidates)),
          random_(random),
          components_(graph),
          state_(graph.num_nodes(), kMissing),
          num_missing_(graph.num_nodes()) {}

    [[nodiscard]] bool is_complete() const noexcept { return num_missing_ == 0; }
    [[nodiscard]] std::int64_t largest_size() const noexcept { return components_.largest_size(); }

    void add(Node node) {
        components_.add(node);
        state_[node] = kPresent;
        --num_missing_;
    }

    /// Add the best of some candidates, and return it.
    Node add_best(ImmunizationScore score) {
        choose_candidates();

        // The first of the best ones
        Node best = candidates_.front();
        double lowest = static_cast<double>(state_.size());
        for (const Node node : candidates_) {
            const std::optional<double> value = score == ImmunizationScore::kDegreeAndSizes
                                                    ? degree_and_sizes(node, lowest)
                                                    : num_components(node, lowest);
            if (value) {
                lowest = *value;
                best = node;
            }
        }
        add(best);
        return best;
    }

private:
    // States of the nodes
    static constexpr std::uint8_t kMissing = 0;
    static constexpr std::uint8_t kCandidate = 1;
    static constexpr std::uint8_t kPresent = 2;

    void choose_candidates() {
        if (num_missing_ < num_candidates_) {
            // All the nodes that are left, by index
            if (!has_all_) {
                has_all_ = true;
                candidates_.clear();
                for (Node node = 0; node < static_cast<Node>(state_.size()); ++node) {
                    if (state_[node] == kMissing) candidates_.push_back(node);
                }
            } else {
                std::erase_if(candidates_, [&](Node node) { return state_[node] == kPresent; });
            }
            return;
        }

        // Most numbers are discarded when few nodes are missing, and it cannot be predicted which ones:
        // without branches it is much faster
        candidates_.resize(num_candidates_);
        for (std::size_t number = 0; number < num_candidates_;) {
            const Node node = random_.next();
            const std::uint8_t state = state_[node];
            const bool is_new = state == kMissing;
            candidates_[number] = node;
            state_[node] = state | static_cast<std::uint8_t>(is_new);  // kMissing becomes kCandidate
            number += is_new;
        }
        for (const Node node : candidates_) state_[node] = kMissing;
    }

    // The scores are only computed as long as they can be lower than the lowest one: their terms are
    // not negative. This does not change the choice, and most candidates are discarded at once

    [[nodiscard]] std::optional<double> degree_and_sizes(Node node, double lowest) {
        const double degree = effective_degrees_[node];
        if (degree >= lowest) return std::nullopt;

        double sizes = 0;
        components_.visit_joined(node, [&](std::int64_t size) {
            sizes += std::sqrt(static_cast<double>(size)) - 1;
            return degree + sizes < lowest;
        });
        const double score = degree + sizes;
        return score < lowest ? std::optional(score) : std::nullopt;
    }

    [[nodiscard]] std::optional<double> num_components(Node node, double lowest) {
        std::int64_t number = 0;
        std::int64_t largest = 0;
        std::int64_t second_largest = 0;
        components_.visit_joined(node, [&](std::int64_t size) {
            ++number;
            if (size > largest) {
                second_largest = largest;
                largest = size;
            } else {
                second_largest = std::max(second_largest, size);
            }
            return static_cast<double>(number) < lowest;
        });
        const double score = static_cast<double>(number) +
                             static_cast<double>(second_largest) / static_cast<double>(state_.size());
        return score < lowest ? std::optional(score) : std::nullopt;
    }

    const std::vector<Node>& effective_degrees_;
    const std::size_t num_candidates_;
    RandomNodes& random_;

    GrowingComponents components_;
    std::vector<std::uint8_t> state_;
    std::size_t num_missing_;

    std::vector<Node> candidates_;
    bool has_all_ = false;  // Whether all the missing nodes are candidates
};

}  // namespace

std::vector<std::int64_t> explosive_immunization(const Graph& graph, std::int64_t switch_size,
                                                 ImmunizationScore score,
                                                 std::int64_t num_candidates, std::uint32_t seed) {
    if (num_candidates < 1) throw std::invalid_argument("there must be at least one candidate");

    const std::vector<Node> degrees = effective_degrees(graph);
    RandomNodes random(graph.num_nodes(), seed);
    std::vector<std::int64_t> added;
    added.reserve(graph.num_nodes());

    // The original code also draws a random number for each node already in the network, plus one,
    // when a score is used for the first time. Here they are only discarded
    random.discard(1);
    std::size_t num_before_switch = 0;
    {
        Immunization network(graph, degrees, num_candidates, random);
        while (!network.is_complete()) {
            added.push_back(network.add_best(ImmunizationScore::kDegreeAndSizes));
            if (num_before_switch == 0 && network.largest_size() > switch_size) {
                num_before_switch = added.size();
            }
        }
    }
    // Sigma 1 always goes on to the end, as in the original code: the random numbers that it uses
    // decide the following candidates
    if (score != ImmunizationScore::kDegreeAndSizes && num_before_switch > 0) {
        added.resize(num_before_switch);
        Immunization network(graph, degrees, num_candidates, random);
        for (const std::int64_t node : added) network.add(static_cast<Node>(node));
        random.discard(added.size() + 1);
        while (!network.is_complete()) added.push_back(network.add_best(score));
    }

    std::ranges::reverse(added);
    return added;
}

}  // namespace ndbench
