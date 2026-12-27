// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ndbench {

/// Random numbers of L'Ecuyer (Communications of the ACM 1988), with the shuffle of Bays and Durham.
///
/// The generator of the authors of CoreHD, needed to solve the ties in the same way.
class RandomGenerator {
public:
    explicit RandomGenerator(std::int64_t seed) : first_(std::max<std::int64_t>(seed, 1)), second_(first_) {
        for (int i = 0; i < num_discarded; ++i) advance(first_, first_multiplier, first_modulus);
        for (std::size_t i = shuffled_.size(); i-- > 0;) {
            advance(first_, first_multiplier, first_modulus);
            shuffled_[i] = first_;
        }
        last_ = shuffled_[0];
    }

    /// A number in [0, 1).
    double uniform() noexcept {
        advance(first_, first_multiplier, first_modulus);
        advance(second_, second_multiplier, second_modulus);

        constexpr auto slot_width = 1 + (first_modulus - 2) / static_cast<std::int64_t>(num_slots);
        auto& slot = shuffled_[static_cast<std::size_t>(last_ / slot_width)];
        last_ = slot - second_;
        slot = first_;
        if (last_ < 1) last_ += first_modulus - 1;

        return std::min((1.0 / first_modulus) * static_cast<double>(last_), 9.9999988e-1);
    }

private:
    static constexpr std::size_t num_slots = 32;
    static constexpr int num_discarded = 8;
    static constexpr std::int64_t first_multiplier = 40014;
    static constexpr std::int64_t first_modulus = 2147483563;
    static constexpr std::int64_t second_multiplier = 40692;
    static constexpr std::int64_t second_modulus = 2147483399;

    static void advance(std::int64_t& state, std::int64_t multiplier, std::int64_t modulus) noexcept {
        state = state * multiplier % modulus;
    }

    std::int64_t first_;
    std::int64_t second_;
    std::array<std::int64_t, num_slots> shuffled_{};
    std::int64_t last_ = 0;
};

}  // namespace ndbench
