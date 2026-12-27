#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <ndbench/graph.hpp>
#include <ndbench/python.hpp>

namespace {

/// Sum of the degrees of the neighbors of each node.
std::vector<std::int64_t> neighbor_degrees(const ndbench::Graph& graph) {
    std::vector<std::int64_t> sums(graph.num_nodes(), 0);
    for (std::size_t node = 0; node < graph.num_nodes(); ++node) {
        for (const ndbench::Node neighbor : graph.neighbors(static_cast<ndbench::Node>(node))) {
            sums[node] += static_cast<std::int64_t>(graph.neighbors(neighbor).size());
        }
    }
    return sums;
}

}  // namespace

NB_MODULE(_native, m) {
    m.def(
        "neighbor_degrees",
        [](const ndbench::Graph& graph) {
            return ndbench::to_numpy(ndbench::without_gil([&] { return neighbor_degrees(graph); }));
        },
        nanobind::arg("graph"), "Return the sum of the degrees of the neighbors of each node.");
}
