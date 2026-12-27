// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-2.0-only
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "min_sum.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using EdgeArray = nb::ndarray<const std::int64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using NodeArray = nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>>;

NodeArray decycling_set(std::int64_t num_nodes, EdgeArray edges, std::uint32_t seed) {
    std::vector<std::int64_t> nodes;
    {
        nb::gil_scoped_release release;
        nodes = min_sum::decycling_set(num_nodes, {edges.data(), edges.size()}, seed);
    }

    // The array owns the vector: nothing is copied
    auto* owned = new std::vector<std::int64_t>(std::move(nodes));
    nb::capsule owner(owned, [](void* pointer) noexcept {
        delete static_cast<std::vector<std::int64_t>*>(pointer);
    });
    return {owned->data(), {owned->size()}, owner};
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "Min-Sum. This module does not use the C++ core of the package, and is GPLv2 only.";

    m.def("decycling_set", &decycling_set, "num_nodes"_a, "edges"_a, "seed"_a,
          "Nodes whose removal leaves a network without cycles, by index (Braunstein et al., 2016).\n\n"
          "The edges are an (M, 2) array: loops and parallel edges are ignored. If the algorithm does not\n"
          "converge, there still are cycles.");
}
