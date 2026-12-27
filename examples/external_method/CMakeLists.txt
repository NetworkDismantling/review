cmake_minimum_required(VERSION 4.0)
project(ndbench_example LANGUAGES CXX)

# The C++ core: graph, components, union-find, dismantlers. It is already compiled
find_package(network_dismantling CONFIG REQUIRED)

ndbench_add_module(_native ndbench_example/native/module.cpp)
install(TARGETS _native LIBRARY DESTINATION ndbench_example)
