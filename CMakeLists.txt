# Compiled parts of the package. Built by scikit-build-core: see pyproject.toml.
cmake_minimum_required(VERSION 4.0)
project(network_dismantling LANGUAGES CXX)

if(NOT SKBUILD)
    message(FATAL_ERROR "Build the package with `pixi run install-local`, not with CMake.")
endif()

# No C++20 modules here, and the scan for them does not find the headers of graph-tool
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(Python 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# Core: graph, incremental components and dismantlers
nanobind_add_module(_core NB_STATIC
    src/core/bindings.cpp
    src/core/components.cpp
    src/core/dismantlers.cpp
    src/core/graph.cpp
)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_options(_core PRIVATE -Wall -Wextra)
install(TARGETS _core LIBRARY DESTINATION network_dismantling)

# Reverse greedy reinsertion
add_subdirectory(network_dismantling/greedy_reinsertion)
