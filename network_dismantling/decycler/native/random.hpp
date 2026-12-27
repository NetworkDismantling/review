// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ndbench {

/// The numbers of rand() in the GNU C library, after srand(seed).
///
/// The program of the authors uses them on Linux: with the same ones it gives the published results.
class LinuxRandom {
public:
    explicit LinuxRandom(std::uint32_t seed) {
        constexpr std::int64_t kMultiplier = 16807;
        constexpr std::int64_t kModulus = 2147483647;

        state_[0] = seed == 0 ? 1 : seed;
        for (std::size_t i = 1; i < state_.size(); ++i) {
            // The previous number is signed
            const std::int64_t next = kMultiplier * static_cast<std::int32_t>(state_[i - 1]) % kModulus;
            state_[i] = static_cast<std::uint32_t>(next < 0 ? next + kModulus : next);
        }
        for (std::size_t i = 0; i < 10 * state_.size(); ++i) next();
    }

    /// From 0 to 2^31 - 1.
    std::uint32_t next() noexcept {
        const std::uint32_t sum = state_[oldest_] + state_[(oldest_ + kLag) % state_.size()];
        state_[oldest_] = sum;
        oldest_ = (oldest_ + 1) % state_.size();
        return sum >> 1;
    }

private:
    static constexpr std::size_t kLag = 28;

    std::array<std::uint32_t, 31> state_{};
    std::size_t oldest_ = 3;  // The library starts from here
};

/// The shuffle of the GNU C++ library (std::random_shuffle).
template <typename T>
void shuffle(std::vector<T>& values, LinuxRandom& random) {
    for (std::size_t i = 1; i < values.size(); ++i) {
        std::swap(values[i], values[random.next() % (i + 1)]);
    }
}

}  // namespace ndbench
