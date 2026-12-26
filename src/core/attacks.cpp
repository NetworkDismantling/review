// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include "attacks.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <stdexcept>

namespace ndbench {

namespace {

// `Components` is made for one sequence of removals on a large network. Here millions of attacks on
// a few nodes are compared: a set of nodes fits in one integer, whose bits are the nodes, and
// measuring all the components from scratch is 5 to 13 times faster than updating them.
using NodeSet = std::uint64_t;
constexpr std::int64_t max_nodes = 64;

/// The set of the first nodes.
NodeSet first_nodes(std::int64_t count) {
    return count == 0 ? 0 : ~NodeSet{0} >> (max_nodes - count);
}

/// Next set with as many nodes, in numerical order. The set must not be empty, nor the last one.
NodeSet next_combination(NodeSet set) {
    const auto carried = set + (set & -set);
    // Two shifts: one of 64 bits would be undefined behaviour
    return carried | ((carried ^ set) >> 2 >> std::countr_zero(set));
}

/// Size of the largest component, or of any component larger than `give_up_above`.
int largest_component_size(const std::vector<NodeSet>& neighbors, NodeSet nodes,
                           int give_up_above) {
    int largest = 0;
    // The nodes left cannot change the result if they are too few
    while (std::popcount(nodes) > largest) {
        NodeSet component = nodes & -nodes;
        NodeSet to_visit = component;
        while (to_visit != 0) {
            const auto found = neighbors[std::countr_zero(to_visit)] & nodes & ~component;
            component |= found;
            to_visit = (to_visit & (to_visit - 1)) | found;
        }
        largest = std::max(largest, std::popcount(component));
        if (largest > give_up_above) {
            break;
        }
        nodes ^= component;
    }
    return largest;
}

}  // namespace

BestAttacks best_attacks(const Graph& graph, std::int64_t removals_num) {
    const auto num_nodes = static_cast<std::int64_t>(graph.num_nodes());
    if (num_nodes > max_nodes) {
        throw std::invalid_argument("the network has more than 64 nodes");
    }
    if (removals_num < 0 || removals_num > num_nodes) {
        throw std::invalid_argument("the number of removals is not between 0 and that of the nodes");
    }

    std::vector<NodeSet> neighbors(num_nodes, 0);
    for (std::int64_t node = 0; node < num_nodes; ++node) {
        for (const auto neighbor : graph.neighbors(static_cast<Node>(node))) {
            neighbors[node] |= NodeSet{1} << neighbor;
        }
    }

    const auto all_nodes = first_nodes(num_nodes);
    const auto last = all_nodes & ~first_nodes(num_nodes - removals_num);
    BestAttacks best{num_nodes, 0, std::vector<std::int64_t>(num_nodes, 0)};
    for (auto attack = first_nodes(removals_num);; attack = next_combination(attack)) {
        const std::int64_t lcc_size = largest_component_size(neighbors, all_nodes & ~attack,
                                                             static_cast<int>(best.lcc_size));
        if (lcc_size < best.lcc_size) {
            best.lcc_size = lcc_size;
            best.num_attacks = 0;
            std::ranges::fill(best.occurrences, 0);
        }
        if (lcc_size == best.lcc_size) {
            ++best.num_attacks;
            for (auto left = attack; left != 0; left &= left - 1) {
                ++best.occurrences[std::countr_zero(left)];
            }
        }
        if (attack == last) {
            return best;
        }
    }
}

}  // namespace ndbench
