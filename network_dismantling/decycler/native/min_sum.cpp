// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-2.0-only
//
// Derived from the code of Alfredo Braunstein (see LICENSE and original/). Written again: the algorithm
// and its output are the same. It must not use the C++ core, which has another license: see CMakeLists.txt.
#include "min_sum.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "random.hpp"

namespace min_sum {

namespace {

using Node = std::int32_t;

// Defaults of the program of the authors. Its noise is left out, because it is never added: the program
// does it before the nodes exist
constexpr int kDepth = 20;  // Largest number of steps before a node becomes a leaf
constexpr int kMaxIterations = 10000;
constexpr int kMaxStableIterations = 30;  // Without changes in the solution
constexpr float kTolerance = 1e-5F;
constexpr float kReinforcement = 1e-3F;  // Growth at each iteration
constexpr float kRemovalCost = 0.1F;     // mu
constexpr float kTimeCost = 1e-5F;       // rho
constexpr float kInfinity = 1e20F;

/// A value for each time at which a node can become a leaf. At time 0 it is removed. The last one
/// means never: the node may be in a cycle.
using Times = std::array<float, kDepth + 1>;

/// The two cases are: the receiver does not have to become a leaf before the sender, or it has to.
struct Message {
    Times free{};
    Times constrained{};
};

/// The larger of the two. Unlike std::max, it is a value: the compiler can use vector instructions.
float larger(float a, float b) { return a < b ? b : a; }

/// The neighbors of each node, without loops and parallel edges, in the order of the edges.
std::vector<std::vector<Node>> neighbor_lists(std::int64_t num_nodes, std::span<const std::int64_t> endpoints) {
    if (num_nodes < 0 || num_nodes >= std::numeric_limits<Node>::max()) {
        throw std::invalid_argument("invalid number of nodes");
    }
    std::vector<std::vector<Node>> neighbors(static_cast<std::size_t>(num_nodes));
    for (std::size_t i = 0; i + 1 < endpoints.size(); i += 2) {
        const std::int64_t source = endpoints[i];
        const std::int64_t target = endpoints[i + 1];
        if (std::min(source, target) < 0 || std::max(source, target) >= num_nodes) {
            throw std::invalid_argument("the endpoint of an edge is not a node of the network");
        }
        if (source == target) continue;
        neighbors[source].push_back(static_cast<Node>(target));
        neighbors[target].push_back(static_cast<Node>(source));
    }

    std::vector<Node> last_seen_by(neighbors.size(), -1);
    for (std::size_t node = 0; node < neighbors.size(); ++node) {
        std::erase_if(neighbors[node], [&](Node neighbor) {
            const bool is_repeated = last_seen_by[neighbor] == static_cast<Node>(node);
            last_seen_by[neighbor] = static_cast<Node>(node);
            return is_repeated;
        });
    }
    return neighbors;
}

/// The 2-core, with the messages between its nodes.
class MinSum {
public:
    explicit MinSum(const std::vector<std::vector<Node>>& network) { build_core(network); }

    std::vector<std::int64_t> run(std::uint32_t seed) {
        if (nodes_.empty()) return {};

        LinuxRandom random(seed);
        int num_stable_iterations = 0;
        for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
            shuffle(update_order_, random);
            const float reinforcement = kReinforcement * static_cast<float>(iteration);
            float error = 0;
            bool has_changed = false;
            for (const Node node : update_order_) {
                if (node == kOutside) continue;
                error = larger(error, update(node, reinforcement));
                has_changed |= choose_time(node);
            }

            // At the first iteration the nodes out of the 2-core also change, in the original code
            const bool is_stable = iteration > 0 && !has_changed && is_consistent();
            num_stable_iterations = is_stable ? num_stable_iterations + 1 : 0;
            if (error <= kTolerance || num_stable_iterations >= kMaxStableIterations) break;
        }

        std::vector<std::int64_t> removed;
        for (std::size_t node = 0; node < nodes_.size(); ++node) {
            if (times_[node] == 0) removed.push_back(nodes_[node]);
        }
        return removed;
    }

private:
    static constexpr Node kOutside = -1;

    [[nodiscard]] std::size_t degree(Node node) const { return offsets_[node + 1] - offsets_[node]; }

    void build_core(const std::vector<std::vector<Node>>& network) {
        const auto num_nodes = static_cast<Node>(network.size());
        std::vector<Node> degrees(network.size());
        std::vector<bool> in_core(network.size(), true);
        std::vector<Node> leaving;
        for (Node node = 0; node < num_nodes; ++node) {
            degrees[node] = static_cast<Node>(network[node].size());
            if (degrees[node] <= 1) {
                in_core[node] = false;
                leaving.push_back(node);
            }
        }
        while (!leaving.empty()) {
            const Node node = leaving.back();
            leaving.pop_back();
            for (const Node neighbor : network[node]) {
                if (in_core[neighbor] && --degrees[neighbor] <= 1) {
                    in_core[neighbor] = false;
                    leaving.push_back(neighbor);
                }
            }
        }

        std::vector<Node> index(network.size(), kOutside);
        for (Node node = 0; node < num_nodes; ++node) {
            if (!in_core[node]) continue;
            index[node] = static_cast<Node>(nodes_.size());
            nodes_.push_back(node);
        }
        if (nodes_.empty()) return;

        // In the original code the nodes start from 1, up to the last one of the 2-core
        update_order_.push_back(kOutside);
        update_order_.insert(update_order_.end(), index.begin(), index.begin() + nodes_.back() + 1);

        offsets_.assign(nodes_.size() + 1, 0);
        for (std::size_t node = 0; node < nodes_.size(); ++node) {
            offsets_[node + 1] = offsets_[node] + static_cast<std::size_t>(degrees[nodes_[node]]);
        }
        // The sums of the messages depend on their order. In the original code: first the neighbors with
        // a lower index, by index, then the others as they are in the network
        reverse_.resize(offsets_.back());
        std::vector<std::size_t> next(offsets_.begin(), offsets_.end() - 1);
        neighbors_.resize(offsets_.back());
        for (std::size_t node = 0; node < nodes_.size(); ++node) {
            for (const Node neighbor : network[nodes_[node]]) {
                if (neighbor < nodes_[node] || !in_core[neighbor]) continue;
                const std::size_t there = next[node]++;
                const std::size_t back = next[index[neighbor]]++;
                neighbors_[there] = index[neighbor];
                neighbors_[back] = static_cast<Node>(node);
                reverse_[there] = back;
                reverse_[back] = there;
            }
        }

        received_.resize(offsets_.back());
        fields_.resize(nodes_.size(), Times{});
        times_.resize(nodes_.size(), 0);
        std::size_t max_degree = 0;
        for (std::size_t node = 0; node < nodes_.size(); ++node) {
            max_degree = std::max(max_degree, degree(static_cast<Node>(node)));
        }
        before_.resize(max_degree);
        best_.resize(max_degree);
        best_if_free_.resize(max_degree);
    }

    /// Send the messages of a node, and return the change of the last one.
    float update(Node node, float reinforcement) {
        const std::size_t begin = offsets_[node];
        const std::size_t num_neighbors = degree(node);

        // For each time of the node, its neighbors must become leaves before it, except for one
        Times sum{};       // All before
        Times largest;     // Gain of the exception
        Times second;      // Gain of the second best exception
        std::array<std::int32_t, kDepth + 1> exception{};
        largest.fill(-kInfinity);
        second.fill(-kInfinity);
        float sum_best = 0;
        float sum_best_if_free = 0;
        for (std::size_t i = 0; i < num_neighbors; ++i) {
            const Message& message = received_[begin + i];
            Times until;  // Best value of a neighbor up to each time
            Times after;  // Best value after it
            until[0] = message.free[0];
            for (int t = 1; t <= kDepth; ++t) until[t] = larger(until[t - 1], message.free[t]);
            after[kDepth] = -kInfinity;
            for (int t = kDepth; t-- > 0;) after[t] = larger(after[t + 1], message.constrained[t + 1]);

            Times& before = before_[i];
            before[0] = 0;
            for (int t = 1; t <= kDepth; ++t) before[t] = until[t - 1];
            for (int t = 1; t < kDepth; ++t) {
                sum[t] += before[t];
                const float gain = larger(message.free[t], after[t]) - before[t];
                const bool is_largest = gain >= largest[t];
                second[t] = is_largest ? largest[t] : larger(second[t], gain);
                largest[t] = is_largest ? gain : largest[t];
                exception[t] = is_largest ? static_cast<std::int32_t>(i) : exception[t];
            }
            best_[i] = larger(message.free[0], after[0]);
            best_if_free_[i] = until[kDepth];
            sum_best += best_[i];
            sum_best_if_free += best_if_free_[i];
        }

        Times& field = fields_[node];
        for (float& value : field) value *= reinforcement;

        float change = 0;
        for (std::size_t i = 0; i < num_neighbors; ++i) {
            const Times& before = before_[i];
            Message message;
            message.free[0] = sum_best - best_[i] - kRemovalCost;
            message.constrained[0] = -kInfinity;
            for (int t = 1; t < kDepth; ++t) {
                const float others = sum[t] - before[t];
                const float gain =
                    larger(0, exception[t] == static_cast<std::int32_t>(i) ? second[t] : largest[t]);
                message.free[t] = minus_time_cost(others, t);
                message.constrained[t] = minus_time_cost(others + gain, t);
            }
            message.free[kDepth] = sum_best_if_free - best_if_free_[i] - 1;
            message.constrained[kDepth] = message.free[kDepth];

            float maximum = -kInfinity;
            for (int t = 0; t <= kDepth; ++t) {
                message.free[t] += field[t];
                message.constrained[t] += field[t];
                maximum = larger(maximum, larger(message.free[t], message.constrained[t]));
            }
            for (int t = 0; t <= kDepth; ++t) {
                message.free[t] -= maximum;
                message.constrained[t] -= maximum;
            }

            // The original code measures the change with the message received from the same neighbor, and
            // only keeps that of the last one
            if (i + 1 == num_neighbors) change = distance(received_[begin + i], message);
            received_[reverse_[begin + i]] = message;
        }

        field[0] += sum_best - kRemovalCost;
        for (int t = 1; t < kDepth; ++t) {
            field[t] += minus_time_cost(sum[t] + larger(0, largest[t]), t);
        }
        field[kDepth] += sum_best_if_free - 1;
        return change;
    }

    /// The original code is compiled with fused multiply-add: a single rounding for the two operations.
    static float minus_time_cost(float value, int time) {
        return std::fma(-static_cast<float>(time), kTimeCost, value);
    }

    static float distance(const Message& a, const Message& b) {
        float maximum = 0;
        for (int t = 0; t <= kDepth; ++t) {
            maximum = larger(maximum, std::fabs(a.free[t] - b.free[t]));
            maximum = larger(maximum, std::fabs(a.constrained[t] - b.constrained[t]));
        }
        return maximum;
    }

    /// Give a node its best time, and return whether it is a new one.
    bool choose_time(Node node) {
        Times& field = fields_[node];
        const auto best = std::ranges::max_element(field);
        const auto time = static_cast<std::int8_t>(best - field.begin());
        const float maximum = *best;
        for (float& value : field) value -= maximum;

        const bool is_new = time != times_[node];
        times_[node] = time;
        return is_new;
    }

    /// Whether all the nodes with a time can become leaves then: all their neighbors but one did.
    [[nodiscard]] bool is_consistent() const {
        for (std::size_t node = 0; node < nodes_.size(); ++node) {
            const int time = times_[node];
            if (time == 0 || time == kDepth) continue;
            std::size_t num_before = 0;
            for (std::size_t arc = offsets_[node]; arc < offsets_[node + 1]; ++arc) {
                num_before += times_[neighbors_[arc]] < time;
            }
            if (num_before + 1 < offsets_[node + 1] - offsets_[node]) return false;
        }
        return true;
    }

    std::vector<Node> nodes_;  // Of the 2-core. In the rest of the class they are numbered from 0
    std::vector<std::size_t> offsets_;
    std::vector<Node> neighbors_;
    std::vector<std::size_t> reverse_;  // The same edge, seen from the neighbor
    std::vector<Message> received_;     // From each neighbor
    std::vector<Times> fields_;
    std::vector<std::int8_t> times_;
    std::vector<Node> update_order_;

    // Of the node being updated, for each neighbor
    std::vector<Times> before_;        // Its best value before each time
    std::vector<float> best_;          // If the node is removed
    std::vector<float> best_if_free_;  // If the node may never become a leaf
};

}  // namespace

std::vector<std::int64_t> decycling_set(std::int64_t num_nodes, std::span<const std::int64_t> endpoints,
                                        std::uint32_t seed) {
    return MinSum(neighbor_lists(num_nodes, endpoints)).run(seed);
}

}  // namespace min_sum
