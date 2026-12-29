// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
//
// Derived from GND.cpp, by Xiao-Long Ren, Niels Gleinig, Dirk Helbing and Nino Antulov-Fantulin, and from
// EnsembleGND.cpp, by Xiao-Long Ren and Nino Antulov-Fantulin (see LICENSE and the original/ folders of
// GND and EGND). Written again: the algorithms and their output are the same.
#include "gnd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <ndbench/components.hpp>

namespace ndbench {

namespace {

/// A connected part of the network. Its nodes have new indices, in the same order.
struct Subgraph {
    std::vector<Node> nodes;  // Their indices in the network
    std::vector<std::size_t> offsets;
    std::vector<Node> targets;

    [[nodiscard]] Node num_nodes() const noexcept { return static_cast<Node>(nodes.size()); }
    [[nodiscard]] std::span<const Node> neighbors(Node node) const noexcept {
        return {targets.data() + offsets[node], targets.data() + offsets[node + 1]};
    }
};

/// Gives the nodes from the highest degree, while the degrees decrease. Ties go to the lowest index.
class HighestDegreeFirst {
public:
    void push(Node node, Node degree) { queue_.emplace(degree, -node); }

    /// @param degree Current degree of each node.
    /// @return The node, or -1 if there are no more.
    Node pop(const std::vector<Node>& degree) {
        while (!queue_.empty()) {
            const auto [known_degree, negative_node] = queue_.top();
            const Node node = -negative_node;
            queue_.pop();
            if (known_degree == degree[node]) return node;
            push(node, degree[node]);
        }
        return -1;
    }

private:
    std::priority_queue<std::pair<Node, Node>> queue_;
};

/// The network from which the nodes are removed.
class DismantledNetwork {
public:
    explicit DismantledNetwork(const Graph& graph)
        : graph_(graph), components_(graph), degree_(graph.num_nodes()), new_index_(graph.num_nodes()) {
        for (Node node = 0; node < static_cast<Node>(graph.num_nodes()); ++node) {
            degree_[node] = static_cast<Node>(graph.neighbors(node).size());
        }
    }

    [[nodiscard]] std::int64_t lcc_size() const noexcept { return components_.lcc_size(); }
    [[nodiscard]] const std::vector<Node>& degree() const noexcept { return degree_; }

    /// Whether a node is in the LCC: if there are several, in the one with the lowest index.
    [[nodiscard]] bool in_lcc(Node node) const {
        if (!components_.in_lcc(node)) return false;
        return components_.slcc_size() < components_.lcc_size() ||
               components_.label(node) == components_.label(first_node_in_lcc());
    }

    [[nodiscard]] Subgraph lcc() {
        Subgraph lcc;
        const Label label = components_.label(first_node_in_lcc());
        for (Node node = 0; node < static_cast<Node>(graph_.num_nodes()); ++node) {
            if (components_.label(node) != label) continue;
            new_index_[node] = lcc.num_nodes();
            lcc.nodes.push_back(node);
        }
        lcc.offsets.push_back(0);
        for (const Node node : lcc.nodes) {
            for (const Node neighbor : graph_.neighbors(node)) {
                if (components_.label(neighbor) == label) lcc.targets.push_back(new_index_[neighbor]);
            }
            lcc.offsets.push_back(lcc.targets.size());
        }
        return lcc;
    }

    void remove(Node node) {
        components_.remove(node);
        for (const Node neighbor : graph_.neighbors(node)) --degree_[neighbor];
    }

private:
    [[nodiscard]] Node first_node_in_lcc() const {
        Node node = 0;
        while (!components_.in_lcc(node)) ++node;
        return node;
    }

    const Graph& graph_;
    Components components_;
    std::vector<Node> degree_;  // Meaningless for the removed nodes
    std::vector<Node> new_index_;
};

/// A random number in [low, high). As std::uniform_real_distribution, whose result depends on the compiler.
template <typename Engine>
double uniform(Engine& engine, double low, double high) {
    constexpr double range = static_cast<double>(Engine::max() - Engine::min()) + 1;
    const auto first = static_cast<double>(engine() - Engine::min());
    const auto second = static_cast<double>(engine() - Engine::min());
    return (first + second * range) / (range * range) * (high - low) + low;
}

/// result = (shift * I - L) * vector, where L is the Laplacian.
void multiply_by_shifted_laplacian(const Subgraph& graph, std::int64_t shift,
                                   const std::vector<double>& vector, std::vector<double>& result) {
    for (Node node = 0; node < graph.num_nodes(); ++node) {
        const auto neighbors = graph.neighbors(node);
        double sum = 0;
        for (const Node neighbor : neighbors) sum += vector[neighbor];
        result[node] = sum + vector[node] * static_cast<double>(shift - std::ssize(neighbors));
    }
}

/// Make the vector orthogonal to the constant one, and its norm 1.
void orthonormalize(std::vector<double>& vector) {
    const double root = std::sqrt(static_cast<double>(vector.size()));
    double inner = 0;
    for (const double value : vector) inner += value / root;

    double norm = 0;
    for (double& value : vector) {
        value -= inner / root;
        norm += value * value;
    }
    norm = std::sqrt(norm);
    for (double& value : vector) value /= norm;
}

template <typename Engine>
std::vector<double> random_vector(std::size_t size, Engine& engine) {
    std::vector<double> vector(size);
    for (double& value : vector) {
        value = uniform(engine, -1, 1);
        uniform(engine, -1, 1);  // For a second vector of the authors, whose initial values are not used
    }
    return vector;
}

std::int64_t max_degree(const Subgraph& graph) {
    std::int64_t highest = 0;
    for (Node node = 0; node < graph.num_nodes(); ++node) {
        highest = std::max<std::int64_t>(highest, std::ssize(graph.neighbors(node)));
    }
    return highest;
}

double num_iterations(const Subgraph& graph) {
    const double log_size = std::log(static_cast<double>(graph.nodes.size()));
    return 30 * log_size * std::sqrt(log_size);
}

/// Approximate the second eigenvector of the Laplacian, by power iteration.
std::vector<double> second_eigenvector(const Subgraph& graph, std::uint32_t seed) {
    std::mt19937 engine(seed);
    std::vector<double> vector = random_vector(graph.nodes.size(), engine);
    std::vector<double> product(vector.size());
    const std::int64_t shift = max_degree(graph);

    for (int i = 0; i < num_iterations(graph); ++i) {
        multiply_by_shifted_laplacian(graph, shift, vector, product);
        multiply_by_shifted_laplacian(graph, shift, product, vector);
        orthonormalize(vector);
    }
    return vector;
}

/// As `second_eigenvector`. The shift makes the matrix positive semidefinite: the iterations converge
/// even if the graph is bipartite, and stop when the vector no longer changes.
std::vector<double> second_eigenvector_of_ensemble(const Subgraph& graph, std::int64_t seed) {
    std::mt19937 engine(static_cast<std::mt19937::result_type>(seed));
    std::vector<double> vector = random_vector(graph.nodes.size(), engine);
    std::vector<double> product(vector.size());
    const std::int64_t shift = 2 * max_degree(graph);

    for (int i = 0; i < num_iterations(graph); ++i) {
        multiply_by_shifted_laplacian(graph, shift, vector, product);
        orthonormalize(product);
        multiply_by_shifted_laplacian(graph, shift, product, vector);
        orthonormalize(vector);
        if (vector == product) break;
    }
    return vector;
}

/// Move to the other part the nodes that have all their neighbors there.
void move_isolated_nodes(const Subgraph& graph, std::vector<double>& side) {
    std::int64_t num_negative = std::ranges::count_if(side, [](double value) { return value < 0; });
    std::int64_t num_positive = std::ssize(side) - num_negative;
    for (Node node = 0; node < graph.num_nodes(); ++node) {
        const auto neighbors = graph.neighbors(node);
        const bool is_isolated = std::ranges::none_of(
            neighbors, [&](Node neighbor) { return side[node] * side[neighbor] >= 0; });
        // No part can become empty
        if (!is_isolated || num_negative <= 1 || num_positive <= 1) continue;
        // Its previous part only: the authors do not update the size of the other one
        --(side[node] < 0 ? num_negative : num_positive);
        side[node] = side[neighbors.front()];
    }
}

/// Choose nodes that cover all the edges between the two parts: each time, the one with the most
/// edges that are not covered yet.
///
/// @param is_cut Whether the edge between two nodes is between the parts.
template <typename IsCut>
std::vector<Node> cover_cut(const Subgraph& graph, IsCut is_cut) {
    std::vector<Node> num_uncovered(graph.nodes.size(), 0);
    HighestDegreeFirst queue;
    for (Node node = 0; node < graph.num_nodes(); ++node) {
        num_uncovered[node] = static_cast<Node>(std::ranges::count_if(
            graph.neighbors(node), [&](Node neighbor) { return is_cut(node, neighbor); }));
        if (num_uncovered[node] > 0) queue.push(node, num_uncovered[node]);
    }

    std::vector<Node> cover;
    while (true) {
        const Node node = queue.pop(num_uncovered);
        if (node == -1 || num_uncovered[node] == 0) return cover;
        cover.push_back(node);
        num_uncovered[node] = 0;
        for (const Node neighbor : graph.neighbors(node)) {
            // The edges of the nodes already in the cover are not counted
            if (is_cut(node, neighbor) && num_uncovered[neighbor] > 0) --num_uncovered[neighbor];
        }
    }
}

/// Remove the cover of a cut of the LCC, until the target is reached.
///
/// @param choose_cover Given the LCC, return the cover.
template <typename ChooseCover>
std::vector<std::int64_t> dismantle(const Graph& graph, std::int64_t max_component_size,
                                    ChooseCover choose_cover) {
    // Single nodes cannot be split
    max_component_size = std::max<std::int64_t>(max_component_size, 1);

    DismantledNetwork network(graph);
    std::vector<std::int64_t> removed;
    while (network.lcc_size() > max_component_size) {
        const Subgraph lcc = network.lcc();
        const std::vector<Node> cover = choose_cover(lcc);
        if (cover.empty()) {
            throw std::runtime_error("cannot split a component of " + std::to_string(lcc.nodes.size()) +
                                     " nodes: the values of its eigenvector do not change sign");
        }

        HighestDegreeFirst queue;
        for (const Node node : cover) queue.push(lcc.nodes[node], network.degree()[lcc.nodes[node]]);
        for (Node node = queue.pop(network.degree()); node != -1; node = queue.pop(network.degree())) {
            // Those that the previous removals detached from the LCC are kept
            if (network.lcc_size() == 1 || !network.in_lcc(node)) continue;
            network.remove(node);
            removed.push_back(node);
        }
    }
    return removed;
}

}  // namespace

std::vector<std::int64_t> gnd(const Graph& graph, std::int64_t max_component_size,
                              std::uint32_t seed) {
    return dismantle(graph, max_component_size, [seed](const Subgraph& lcc) {
        const std::vector<double> side = second_eigenvector(lcc, seed);
        return cover_cut(lcc, [&](Node a, Node b) { return side[a] * side[b] < 0; });
    });
}

std::vector<std::int64_t> ensemble_gnd_run(const Graph& graph, std::int64_t max_component_size,
                                           std::int64_t seed) {
    return dismantle(graph, max_component_size, [seed](const Subgraph& lcc) {
        std::vector<double> side = second_eigenvector_of_ensemble(lcc, seed);
        move_isolated_nodes(lcc, side);
        // Unlike in GND, the nodes whose value is 0 are separated from all the others
        return cover_cut(lcc, [&](Node a, Node b) { return a != b && side[a] * side[b] <= 0; });
    });
}

std::vector<std::int64_t> ensemble_seeds(std::int64_t num_runs, std::uint32_t seed) {
    std::mt19937 engine(seed);
    std::vector<std::int64_t> seeds(num_runs);
    for (std::int64_t& run_seed : seeds) {
        run_seed = static_cast<std::int64_t>(uniform(engine, 1, static_cast<double>(num_runs * num_runs)));
    }
    return seeds;
}

}  // namespace ndbench
