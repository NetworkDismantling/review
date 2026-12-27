// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// The score of a node that is not in the network yet. The lowest is added first.
enum class ImmunizationScore {
    /// sigma 1: the effective degree, plus the square roots of the sizes of the components that the
    /// node would join.
    kDegreeAndSizes = 1,
    /// sigma 2: the number of these components, then the size of the second largest.
    kNumComponents = 2,
};

/// Explosive Immunization (Clusella et al., Physical Review Letters 2016).
///
/// The network starts empty. Each time, some candidates are chosen at random among the missing nodes,
/// and the one with the lowest score is added. The nodes are removed in the opposite order.
///
/// This function gives the same result as the code of the authors, if both use the same random
/// numbers.
///
/// @param switch_size The nodes are added with sigma 1 until a component is larger than this.
/// @param score The score to use from there on.
/// @param num_candidates Number of candidates, at least 1.
/// @param seed Seed of the choice of the candidates.
/// @return All the nodes, in order of removal.
std::vector<std::int64_t> explosive_immunization(const Graph& graph, std::int64_t switch_size,
                                                 ImmunizationScore score,
                                                 std::int64_t num_candidates, std::uint32_t seed);

}  // namespace ndbench
