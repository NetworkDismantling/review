// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>

namespace ndbench {

/// Generalized Network Dismantling (Ren et al., PNAS 2019), with unit costs.
///
/// Split the largest component in two with an approximation of the second eigenvector of its
/// Laplacian, remove a set of nodes that covers all the edges between the two parts, and so on
/// until the target is reached. The cover is always completed, even if the target is reached
/// before.
///
/// This function gives the same result as the code of the authors, ties included.
///
/// @param max_component_size Target size of the largest component.
/// @param seed Seed of the random values from which each eigenvector starts.
/// @return The nodes to remove, in order.
/// @throws std::runtime_error If a component cannot be split.
std::vector<std::int64_t> gnd(const Graph& graph, std::int64_t max_component_size,
                              std::uint32_t seed);

/// A run of Ensemble GND (Ren and Antulov-Fantulin, Complex Networks 2019), with unit costs.
///
/// It is GND with another initial vector and a safer computation of the eigenvector, after which
/// the nodes with all their neighbors in the other part change part.
///
/// @param seed Seed of the initial vector, see `ensemble_seeds`.
std::vector<std::int64_t> ensemble_gnd_run(const Graph& graph, std::int64_t max_component_size,
                                           std::int64_t seed);

/// The seeds of the runs of an ensemble, as in the code of the authors: they depend on their number.
///
/// @param seed Seed of the engine that draws them. The authors use the default one of the engine.
std::vector<std::int64_t> ensemble_seeds(std::int64_t num_runs, std::uint32_t seed);

}  // namespace ndbench
