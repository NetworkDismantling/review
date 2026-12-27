// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Which of the removed nodes is put back first.
enum class ReinsertionCriterion {
    /// The one that ends up in the smallest component.
    /// Braunstein et al., PNAS 2016, https://doi.org/10.1073/pnas.1605083113
    smallest_component,
    /// The one that joins the fewest components.
    /// Morone et al., Scientific Reports 2016, https://doi.org/10.1038/srep30062
    fewest_components,
    /// The one that gives the smallest LCC.
    /// Mugisha and Zhou, Physical Review E 2016, https://doi.org/10.1103/PhysRevE.94.012305
    smallest_lcc,
};

/// Put back removed nodes one at a time, choosing the best one at every step.
///
/// Nodes that would create a component larger than the limit are never put back.
///
/// @param removed The removed nodes. If more nodes are equally good, the first in this sequence is
///     put back.
/// @param max_component_size Size limit. Components that are already larger are not changed.
/// @return The nodes put back, in order. If there are removed nodes, at least one is left out.
/// @throws std::invalid_argument If a removed node does not exist or is repeated.
std::vector<std::int64_t> greedy_reinsertion(const Graph& graph,
                                             std::span<const std::int64_t> removed,
                                             std::int64_t max_component_size,
                                             ReinsertionCriterion criterion);

}  // namespace ndbench
