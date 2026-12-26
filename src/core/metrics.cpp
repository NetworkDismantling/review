// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include "metrics.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>

namespace ndbench {

namespace {

constexpr double damping = 0.85;
// Much lower than the difference that makes two scores distinct, see `rescoring.cpp`
constexpr double pagerank_tolerance = 1e-12;
constexpr double eigenvector_tolerance = 1e-12;
constexpr int max_eigenvector_iterations = 10'000;
// The product of the matrix by the solution is updated, and computed only once in a while: the
// rounding errors accumulate
constexpr int product_refresh = 20;

using Vector = std::vector<double>;

double dot(const Vector& a, const Vector& b) {
    // The compiler cannot change the order of a sum. Independent ones can use vector instructions.
    constexpr std::size_t width = 8;
    std::array<double, width> sums{};
    std::size_t i = 0;
    for (; i + width <= a.size(); i += width) {
        for (std::size_t j = 0; j < width; ++j) {
            sums[j] += a[i + j] * b[i + j];
        }
    }
    double sum = 0;
    for (; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    for (const double partial_sum : sums) {
        sum += partial_sum;
    }
    return sum;
}

void scale(Vector& vector, double factor) {
    for (auto& value : vector) {
        value *= factor;
    }
}

/// a += factor * b
void add(Vector& a, double factor, const Vector& b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] += factor * b[i];
    }
}

void multiply(const Subgraph& component, const Vector& x, Vector& result) {
    result.resize(x.size());
    for (std::size_t node = 0; node < x.size(); ++node) {
        double sum = 0;
        for (const Node neighbor : component.neighbors(node)) {
            sum += x[neighbor];
        }
        result[node] = sum;
    }
}

/// Leading eigenvector of a symmetric matrix of size 3 at most, with the method of Jacobi.
std::array<double, 3> leading_eigenvector(std::array<std::array<double, 3>, 3> matrix, int size) {
    std::array<std::array<double, 3>, 3> vectors{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off_diagonal = 0;
        for (int p = 0; p < size; ++p) {
            for (int q = p + 1; q < size; ++q) {
                off_diagonal += std::abs(matrix[p][q]);
                if (matrix[p][q] == 0) {
                    continue;
                }
                const double theta = (matrix[q][q] - matrix[p][p]) / (2 * matrix[p][q]);
                const double t = std::copysign(1.0, theta) / (std::abs(theta) + std::hypot(theta, 1.0));
                const double c = 1 / std::hypot(t, 1.0);
                const double s = t * c;
                for (int k = 0; k < size; ++k) {
                    const double kp = matrix[k][p];
                    const double kq = matrix[k][q];
                    matrix[k][p] = c * kp - s * kq;
                    matrix[k][q] = s * kp + c * kq;
                }
                for (int k = 0; k < size; ++k) {
                    const double pk = matrix[p][k];
                    const double qk = matrix[q][k];
                    matrix[p][k] = c * pk - s * qk;
                    matrix[q][k] = s * pk + c * qk;
                    const double vp = vectors[k][p];
                    const double vq = vectors[k][q];
                    vectors[k][p] = c * vp - s * vq;
                    vectors[k][q] = s * vp + c * vq;
                }
            }
        }
        if (off_diagonal == 0) {
            break;
        }
    }

    int best = 0;
    for (int i = 1; i < size; ++i) {
        if (matrix[i][i] > matrix[best][best]) {
            best = i;
        }
    }
    return {vectors[0][best], vectors[1][best], vectors[2][best]};
}

/// Shortest paths from one source at a time.
class PathCounter {
public:
    /// @param weights How many nodes are represented by each one.
    PathCounter(const Subgraph& graph, const std::vector<std::int64_t>& weights)
        : graph_(&graph),
          weights_(&weights),
          distance_(graph.num_nodes(), -1),
          num_paths_(graph.num_nodes()),
          shares_(graph.num_nodes()) {
        order_.reserve(graph.num_nodes());
    }

    /// Add the dependencies of a source to the scores.
    void add_source(Node source, Vector& scores) {
        order_.assign(1, source);
        distance_[source] = 0;
        num_paths_[source] = 1;
        for (std::size_t i = 0; i < order_.size(); ++i) {
            const Node node = order_[i];
            const Node next_distance = distance_[node] + 1;
            for (const Node neighbor : graph_->neighbors(node)) {
                if (distance_[neighbor] < 0) {
                    distance_[neighbor] = next_distance;
                    num_paths_[neighbor] = 0;
                    order_.push_back(neighbor);
                }
                if (distance_[neighbor] == next_distance) {
                    num_paths_[neighbor] += num_paths_[node];
                }
            }
        }

        const auto source_weight = static_cast<double>((*weights_)[source]);
        for (std::size_t i = order_.size() - 1; i > 0; --i) {
            const Node node = order_[i];
            const double dependency =
                num_paths_[node] * sum_at_distance(node, distance_[node] + 1, shares_);
            shares_[node] = (static_cast<double>((*weights_)[node]) + dependency) / num_paths_[node];
            scores[node] += source_weight * dependency;
        }
        for (const Node node : order_) {
            distance_[node] = -1;
        }
    }

private:
    /// Sum of the values of the neighbors at a certain distance from the source.
    [[nodiscard]] double sum_at_distance(Node node, Node distance, const Vector& values) const {
        double sum = 0;
        for (const Node neighbor : graph_->neighbors(node)) {
            sum += distance_[neighbor] == distance ? values[neighbor] : 0.0;
        }
        return sum;
    }

    const Subgraph* graph_;
    const std::vector<std::int64_t>* weights_;
    std::vector<Node> order_;
    std::vector<Node> distance_;
    Vector num_paths_;
    Vector shares_;  // Dependency of the source on each node, itself included, for each path
};

/// The component without the branches that are trees.
struct Core {
    Subgraph graph;  // The nodes are indices in the component
    std::vector<std::int64_t> weights;
};

/// Remove the nodes of degree 1 until there are none, and set the part of the scores due to them.
Core fold_trees(const Subgraph& component, Vector& scores) {
    const std::size_t num_nodes = component.num_nodes();
    std::vector<std::size_t> degree(num_nodes);
    std::vector<Node> leaves;
    for (std::size_t node = 0; node < num_nodes; ++node) {
        degree[node] = component.degree(node);
        if (degree[node] == 1) {
            leaves.push_back(static_cast<Node>(node));
        }
    }

    // Nodes in the branches attached to each node, itself included, and squares of their sizes
    std::vector<std::int64_t> weight(num_nodes, 1);
    Vector squares(num_nodes, 0);
    std::vector<bool> is_folded(num_nodes, false);
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const Node leaf = leaves[i];
        if (degree[leaf] == 0) {
            // The last node of a tree
            continue;
        }
        is_folded[leaf] = true;
        for (const Node parent : component.neighbors(leaf)) {
            if (!is_folded[parent]) {
                weight[parent] += weight[leaf];
                squares[parent] += static_cast<double>(weight[leaf]) * static_cast<double>(weight[leaf]);
                if (--degree[parent] == 1) {
                    leaves.push_back(parent);
                }
            }
        }
    }

    // A node is between those of two of its branches, and between its branches and the other nodes
    for (std::size_t node = 0; node < num_nodes; ++node) {
        const auto in_branches = static_cast<double>(weight[node] - 1);
        const auto others = static_cast<double>(num_nodes) - static_cast<double>(weight[node]);
        scores[node] = 2 * in_branches * others + in_branches * in_branches - squares[node];
    }

    Core core;
    std::vector<Node> index(num_nodes);
    for (std::size_t node = 0; node < num_nodes; ++node) {
        if (!is_folded[node]) {
            index[node] = static_cast<Node>(core.graph.nodes.size());
            core.graph.nodes.push_back(static_cast<Node>(node));
            core.weights.push_back(weight[node]);
        }
    }
    core.graph.offsets.push_back(0);
    for (const Node node : core.graph.nodes) {
        for (const Node neighbor : component.neighbors(node)) {
            if (!is_folded[neighbor]) {
                core.graph.targets.push_back(index[neighbor]);
            }
        }
        core.graph.offsets.push_back(core.graph.targets.size());
    }
    return core;
}

}  // namespace

void compute_pagerank(const Subgraph& component, Vector& scores) {
    const std::size_t num_nodes = component.num_nodes();
    if (num_nodes == 1) {
        scores[0] = 1;
        return;
    }

    // What each node gives to its neighbors, updated in place (Gauss-Seidel)
    Vector shares(num_nodes);
    for (std::size_t node = 0; node < num_nodes; ++node) {
        shares[node] = damping * scores[node] / static_cast<double>(component.degree(node));
    }
    double change = 1;
    while (change > pagerank_tolerance) {
        change = 0;
        for (std::size_t node = 0; node < num_nodes; ++node) {
            double score = 1;
            for (const Node neighbor : component.neighbors(node)) {
                score += shares[neighbor];
            }
            change = std::max(change, std::abs(score - scores[node]) / score);
            scores[node] = score;
            shares[node] = damping * score / static_cast<double>(component.degree(node));
        }
    }
}

double compute_eigenvector(const Subgraph& component, Vector& scores) {
    if (component.targets.empty()) {
        scores.assign(scores.size(), 1);
        return 0;
    }

    // Conjugate gradient on the Rayleigh quotient: every step finds the best vector among the
    // combinations of the current one, the residual and the previous direction. Unlike the power
    // iteration, it also converges on bipartite networks.
    Vector& x = scores;
    // The starting point must not be orthogonal to the solution, whose entries are all positive
    const double mean = std::sqrt(dot(x, x) / static_cast<double>(x.size()));
    for (auto& value : x) {
        value += mean > 0 ? 1e-3 * mean : 1;
    }
    scale(x, 1 / std::sqrt(dot(x, x)));

    Vector ax, residual, a_residual, direction, a_direction;
    multiply(component, x, ax);
    double eigenvalue = dot(x, ax);
    for (int iteration = 0; iteration < max_eigenvector_iterations; ++iteration) {
        residual = ax;
        add(residual, -eigenvalue, x);
        double norm = std::sqrt(dot(residual, residual));
        if (norm <= eigenvector_tolerance * eigenvalue) {
            break;
        }
        scale(residual, 1 / norm);
        // Again, because the rounding errors are now comparable with the residual
        add(residual, -dot(residual, x), x);
        scale(residual, 1 / std::sqrt(dot(residual, residual)));
        multiply(component, residual, a_residual);

        int size = 2;
        if (!direction.empty()) {
            for (int repetition = 0; repetition < 2; ++repetition) {
                const double along_x = dot(direction, x);
                add(direction, -along_x, x);
                add(a_direction, -along_x, ax);
                const double along_residual = dot(direction, residual);
                add(direction, -along_residual, residual);
                add(a_direction, -along_residual, a_residual);
                norm = std::sqrt(dot(direction, direction));
                if (norm < 1e-14) {
                    break;
                }
                scale(direction, 1 / norm);
                scale(a_direction, 1 / norm);
            }
            size = norm < 1e-14 ? 2 : 3;
        }

        std::array<std::array<double, 3>, 3> projected{};
        projected[0][0] = eigenvalue;
        projected[0][1] = projected[1][0] = dot(x, a_residual);
        projected[1][1] = dot(residual, a_residual);
        if (size == 3) {
            projected[0][2] = projected[2][0] = dot(x, a_direction);
            projected[1][2] = projected[2][1] = dot(residual, a_direction);
            projected[2][2] = dot(direction, a_direction);
        }
        const auto weights = leading_eigenvector(projected, size);

        // New direction: the step, without the component along x
        if (size == 3) {
            scale(direction, weights[2]);
            scale(a_direction, weights[2]);
        } else {
            direction.assign(x.size(), 0);
            a_direction.assign(x.size(), 0);
        }
        add(direction, weights[1], residual);
        add(a_direction, weights[1], a_residual);
        scale(x, weights[0]);
        add(x, 1, direction);
        const double length = std::sqrt(dot(x, x));
        scale(x, 1 / length);
        if (iteration % product_refresh == product_refresh - 1) {
            multiply(component, x, ax);
        } else {
            scale(ax, weights[0]);
            add(ax, 1, a_direction);
            scale(ax, 1 / length);
        }
        eigenvalue = dot(x, ax);
    }

    for (auto& value : x) {
        value = std::abs(value);
    }
    return eigenvalue;
}

void compute_betweenness(const Subgraph& component, Vector& scores, int num_threads) {
    const Core core = fold_trees(component, scores);
    const std::size_t num_sources = core.graph.num_nodes();
    if (num_sources < 3) {
        return;
    }

    // The sum of floating-point numbers depends on their order. The sources are thus always
    // divided in the same way, whatever the number of threads.
    constexpr std::size_t num_chunks = 64;
    std::vector<Vector> partial_scores(std::min(num_chunks, num_sources));
    std::atomic<std::size_t> next_chunk = 0;
    const auto work = [&] {
        PathCounter counter(core.graph, core.weights);
        for (std::size_t chunk; (chunk = next_chunk++) < partial_scores.size();) {
            partial_scores[chunk].assign(num_sources, 0);
            for (std::size_t source = chunk; source < num_sources; source += partial_scores.size()) {
                counter.add_source(static_cast<Node>(source), partial_scores[chunk]);
            }
        }
    };

    // Starting a thread is slower than a small component
    constexpr std::size_t min_parallel_cost = 1'000'000;
    const bool is_small = num_sources * core.graph.targets.size() < min_parallel_cost;
    std::vector<std::jthread> threads;
    for (int i = 1; i < num_threads && !is_small; ++i) {
        threads.emplace_back(work);
    }
    work();
    threads.clear();  // Wait for them

    for (const auto& chunk_scores : partial_scores) {
        for (std::size_t node = 0; node < num_sources; ++node) {
            scores[core.graph.nodes[node]] += chunk_scores[node];
        }
    }
}

}  // namespace ndbench
