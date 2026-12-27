// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-2.0-only
//
// Replaces std::random_shuffle() in the code of the authors, that uses rand(): the results depend on the
// libraries of the system. These are the ones of Linux, with which the published results were computed.
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

// The last 31 numbers of the generator, from the oldest
static std::deque<std::uint32_t> state;

static std::uint32_t ndbench_rand() {
    state.push_back(state[0] + state[28]);
    state.pop_front();
    return state.back() >> 1;
}

// Same as srand() of the GNU C library. Without it, the seed is 1
void ndbench_seed(unsigned seed) {
    std::int64_t number = static_cast<std::int32_t>(seed == 0 ? 1 : seed);
    std::vector<std::uint32_t> first{static_cast<std::uint32_t>(number)};
    while (first.size() < 31) {
        number = 16807 * number % 2147483647;
        if (number < 0) number += 2147483647;
        first.push_back(static_cast<std::uint32_t>(number));
    }
    // The first three are repeated: the last 31 numbers start from the fourth
    state.assign(first.begin() + 3, first.end());
    state.insert(state.end(), first.begin(), first.begin() + 3);
    for (int i = 0; i < 310; ++i) ndbench_rand();
}

// Same as std::random_shuffle() of the GNU C++ library
void ndbench_shuffle(std::vector<int> &values) {
    for (std::size_t i = 1; i < values.size(); ++i) {
        std::swap(values[i], values[ndbench_rand() % (i + 1)]);
    }
}
