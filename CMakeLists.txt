# Compiled parts of the package. Built by scikit-build-core: see pyproject.toml.
cmake_minimum_required(VERSION 4.0)
project(network_dismantling LANGUAGES CXX)

if(NOT SKBUILD)
    message(FATAL_ERROR "Build the package with `pixi run install-local`, not with CMake.")
endif()

# No C++20 modules here
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(Python 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# Core: graph, incremental components, dismantlers, node metrics, reinsertion, brute force and the
# algorithms already ported from the original implementations
nanobind_add_module(_core NB_STATIC
    src/core/attacks.cpp
    src/core/bindings.cpp
    src/core/collective_influence.cpp
    src/core/components.cpp
    src/core/dismantlers.cpp
    src/core/forest.cpp
    src/core/graph.cpp
    src/core/metrics.cpp
    src/core/reinsertion.cpp
    src/core/rescoring.cpp
)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_options(_core PRIVATE -Wall -Wextra)
install(TARGETS _core LIBRARY DESTINATION network_dismantling)
