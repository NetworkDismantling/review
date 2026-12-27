# Part of the Network Dismantling review. SPDX-License-Identifier: GPL-2.0-only
#
# Min-Sum is an independent module. It derives from code released under the GPLv2 only, that cannot be linked
# with the C++ core (GPLv3): it does not include nor link anything of it, and exchanges only NumPy arrays.
nanobind_add_module(decycler_native NB_STATIC module.cpp min_sum.cpp)
target_compile_features(decycler_native PRIVATE cxx_std_20)
# Without contractions (fused multiply-add), the rounding does not depend on the processor
target_compile_options(decycler_native PRIVATE -Wall -Wextra -ffp-contract=off)
