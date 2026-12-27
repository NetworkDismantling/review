// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-only
//
// Replaces rand() and srand() in the code of the authors, see the Makefile. Those of the C library give
// different numbers on each system.
#include <random>

static std::mt19937 engine;

extern "C" void ndbench_srand(unsigned int seed) { engine.seed(seed); }

// From 0 to 2^31 - 2. RAND_MAX, that is 2^31 - 1 on Linux and macOS, is skipped: with it the authors' code
// chooses the node after the last one, and reads out of its arrays. A network with 100 thousand nodes
// and 1000 candidates needs more than 500 million numbers
extern "C" int ndbench_rand() {
    while (true) {
        const auto number = static_cast<int>(engine() >> 1);
        if (number != 2147483647) return number;
    }
}
