// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
/// What the Python bindings of the core and of the methods have in common.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace ndbench {

/// Arguments: a sequence of nodes, and an array with a row for each edge.
using NodeArray = nanobind::ndarray<const std::int64_t, nanobind::ndim<1>, nanobind::c_contig,
                                    nanobind::device::cpu>;
using EdgeArray = nanobind::ndarray<const std::int64_t, nanobind::shape<-1, 2>, nanobind::c_contig,
                                    nanobind::device::cpu>;

/// Give the vector to NumPy, without copying it.
inline nanobind::ndarray<nanobind::numpy, std::int64_t, nanobind::ndim<1>> to_numpy(
    std::vector<std::int64_t>&& values) {
    auto* owned = new std::vector<std::int64_t>(std::move(values));
    nanobind::capsule owner(owned, [](void* pointer) noexcept {
        delete static_cast<std::vector<std::int64_t>*>(pointer);
    });
    return {owned->data(), {owned->size()}, owner};
}

/// Call a function that does not use Python, while the other threads of Python can run.
template <typename Function>
auto without_gil(Function&& function) {
    nanobind::gil_scoped_release release;
    return std::forward<Function>(function)();
}

}  // namespace ndbench
