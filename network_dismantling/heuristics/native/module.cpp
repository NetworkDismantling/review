// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <nanobind/nanobind.h>

#include <cstdint>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

#include "rescoring.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, m) {
    m.doc() = "Node metrics computed again after each removal.";

    nb::enum_<ndbench::NodeMetric>(m, "NodeMetric",
                                   "Node metrics that can be computed again after each removal.")
        .value("DEGREE", ndbench::NodeMetric::degree, "Number of edges.")
        .value("PAGERANK", ndbench::NodeMetric::pagerank, "PageRank, with damping factor 0.85.")
        .value("EIGENVECTOR", ndbench::NodeMetric::eigenvector,
               "Leading eigenvector of the adjacency matrix.")
        .value("BETWEENNESS", ndbench::NodeMetric::betweenness, "Shortest-path betweenness.");

    m.def(
        "rescored_removals",
        [](const ndbench::Graph& graph, ndbench::NodeMetric metric, std::int64_t stop_condition,
           int num_threads) {
            return ndbench::to_numpy(ndbench::without_gil([&] {
                return ndbench::rescored_removals(graph, metric, stop_condition, num_threads);
            }));
        },
        "graph"_a, "metric"_a, "stop_condition"_a, "num_threads"_a = 1,
        "Remove the node with the highest score, compute the scores again, and so on.\n\n"
        "Stop when the largest component is not larger than stop_condition. If more nodes have the\n"
        "same score, except for the rounding error, the first is removed. Return the removed nodes,\n"
        "in order. They do not depend on num_threads.");
}
