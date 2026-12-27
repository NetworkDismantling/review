# Compiled parts of the package. Built by scikit-build-core: see pyproject.toml.
#
#   ndbench_core      C++ library: graph, components, dismantlers. It does not know any method
#   _core             its Python module
#   <method>/_native  one Python module for each method, or family of methods, written in C++
#
# A new method does not need any change here: its sources are found in its own folder. Methods can also
# be compiled in another repository, with the files that are installed: see examples/external_method.
# The exceptions are the methods that cannot use the core, e.g. for their license: they define the target
# <method>_native in native/CMakeLists.txt.
cmake_minimum_required(VERSION 4.0)
project(network_dismantling LANGUAGES CXX)

if(NOT SKBUILD)
    message(FATAL_ERROR "Build the package with `pixi run install-local`, not with CMake.")
endif()

# No C++20 modules here
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(Python 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
include(cmake/ndbench_add_module.cmake)

# --- Core ---
file(GLOB core_headers CONFIGURE_DEPENDS src/core/include/ndbench/*.hpp)
add_library(ndbench_core STATIC
    src/core/components.cpp
    src/core/dismantlers.cpp
    src/core/forest.cpp
    src/core/graph.cpp
)
add_library(ndbench::core ALIAS ndbench_core)
target_sources(ndbench_core PUBLIC
    FILE_SET HEADERS BASE_DIRS src/core/include FILES ${core_headers}
)
target_compile_features(ndbench_core PUBLIC cxx_std_20)
target_compile_options(ndbench_core PRIVATE -Wall -Wextra)
set_target_properties(ndbench_core PROPERTIES
    EXPORT_NAME core
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# Modules exchange C++ objects, hence they must agree on their layout. The name of the domain depends on
# the headers: a module compiled with other ones gets a TypeError instead of wrong data.
set(headers_content "")
foreach(header IN LISTS core_headers)
    file(READ ${header} content)
    string(APPEND headers_content "${content}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${header})
endforeach()
string(SHA256 headers_hash "${headers_content}")
string(SUBSTRING ${headers_hash} 0 12 headers_hash)
set(NDBENCH_DOMAIN "ndbench_${headers_hash}")

ndbench_add_module(_core src/core/bindings.cpp)
install(TARGETS _core LIBRARY DESTINATION network_dismantling)

# --- Methods ---
file(GLOB module_files CONFIGURE_DEPENDS network_dismantling/*/native/module.cpp)
foreach(module_file IN LISTS module_files)
    cmake_path(GET module_file PARENT_PATH native_folder)
    cmake_path(GET native_folder PARENT_PATH method_folder)
    cmake_path(GET method_folder FILENAME method)

    if(EXISTS ${native_folder}/CMakeLists.txt)
        add_subdirectory(${native_folder})
    else()
        file(GLOB sources CONFIGURE_DEPENDS ${native_folder}/*.cpp)
        ndbench_add_module(${method}_native ${sources})
    endif()
    set_target_properties(${method}_native PROPERTIES
        OUTPUT_NAME _native
        # Every module has the same name
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${method}
    )
    install(TARGETS ${method}_native LIBRARY DESTINATION network_dismantling/${method})
endforeach()

# --- For the methods in other repositories: find_package(network_dismantling) ---
configure_file(cmake/network_dismantlingConfig.cmake.in network_dismantlingConfig.cmake @ONLY)
install(TARGETS ndbench_core EXPORT ndbench
    ARCHIVE DESTINATION network_dismantling/lib
    FILE_SET HEADERS DESTINATION network_dismantling/include
)
install(EXPORT ndbench
    NAMESPACE ndbench::
    FILE ndbenchTargets.cmake
    DESTINATION network_dismantling/cmake
)
install(FILES
    ${CMAKE_BINARY_DIR}/network_dismantlingConfig.cmake
    cmake/ndbench_add_module.cmake
    DESTINATION network_dismantling/cmake
)
