// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// CoreHD (Zdeborova, Zhang and Zhou, Scientific Reports 2016), without its reinsertion.
///
/// Remove the node with the highest degree in the 2-core, update the 2-core, and so on until it is
/// empty. Then break the trees that are still too large, each time at the node that leaves the
/// smallest components.
///
/// This function gives the same result as the code of the authors, ties included: those between
/// the degrees are solved at random, always with the same seed, and those between the nodes of a
/// tree depend on the order of the edges.
///
/// @param max_component_size Target size of the largest component.
/// @return The nodes to remove, in order. Some may be put back, see `greedy_reinsertion`.
std::vector<std::int64_t> core_hd(const Graph& graph, std::int64_t max_component_size);

}  // namespace ndbench
