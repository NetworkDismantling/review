cmake_minimum_required(VERSION 4.0)

project(greedy_reinsertion CXX)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
if(DEFINED ENV{CONDA_PREFIX})
    set(CONDA_PREFIX $ENV{CONDA_PREFIX})
    message(STATUS "Using CONDA_PREFIX: ${CONDA_PREFIX}")
else()
    message(FATAL_ERROR "CONDA_PREFIX not set. Activate the pixi environment.")
endif()

set(CMAKE_FIND_ROOT_PATH ${CONDA_PREFIX})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

# ---------------------------------------------------------------------------
# C++ standard
# ---------------------------------------------------------------------------
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_PREFIX_PATH ${CONDA_PREFIX})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_LIST_DIR})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_LIST_DIR})

set(Boost_USE_STATIC_LIBS OFF)
set(Boost_USE_MULTITHREADED ON)
set(Boost_USE_STATIC_RUNTIME OFF)

# ---------------------------------------------------------------------------
# Find Python & NumPy
# ---------------------------------------------------------------------------
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module NumPy)

if(Python3_FOUND)
    include_directories(${Python3_INCLUDE_DIRS})
    message(STATUS "Python3_INCLUDE_DIRS: ${Python3_INCLUDE_DIRS}")

    if(Python3_NumPy_FOUND)
        include_directories(${Python3_NumPy_INCLUDE_DIRS})
        message(STATUS "NumPy_INCLUDE_DIRS: ${Python3_NumPy_INCLUDE_DIRS}")
    else()
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import numpy; print(numpy.get_include())"
            OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        include_directories(${NUMPY_INCLUDE_DIR})
        message(STATUS "NumPy include (fallback): ${NUMPY_INCLUDE_DIR}")
    endif()
endif()

# ---------------------------------------------------------------------------
# Find graph-tool
# ---------------------------------------------------------------------------
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
        "import graph_tool, os; print(os.path.join(os.path.dirname(graph_tool.__file__), 'include'))"
    OUTPUT_VARIABLE GRAPH_TOOL_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
        "import graph_tool, os; print(os.path.dirname(graph_tool.__file__))"
    OUTPUT_VARIABLE GRAPH_TOOL_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(NOT EXISTS "${GRAPH_TOOL_INCLUDE_DIR}" OR NOT IS_DIRECTORY "${GRAPH_TOOL_INCLUDE_DIR}")
    message(FATAL_ERROR "Graph-tool include directory not found: ${GRAPH_TOOL_INCLUDE_DIR}")
endif()

# graph-tool >= 4 ships its headers in the source layout; these are the include paths and the
# forced visibility header of its own pkg-config file (graph-tool-py*.pc).
set(GRAPH_TOOL_CORE_INCLUDE_DIR "${GRAPH_TOOL_INCLUDE_DIR}/src/graph")
if(NOT EXISTS "${GRAPH_TOOL_CORE_INCLUDE_DIR}/graph.hh")
    message(FATAL_ERROR "graph-tool >= 4 is required: ${GRAPH_TOOL_CORE_INCLUDE_DIR}/graph.hh not found")
endif()

include_directories(
    ${GRAPH_TOOL_INCLUDE_DIR}
    ${GRAPH_TOOL_INCLUDE_DIR}/boost-workaround
    ${GRAPH_TOOL_INCLUDE_DIR}/pcg-cpp
    ${GRAPH_TOOL_CORE_INCLUDE_DIR}
)
link_directories(${GRAPH_TOOL_LIB_DIR})
message(STATUS "Graph-tool include: ${GRAPH_TOOL_INCLUDE_DIR}")
message(STATUS "Graph-tool lib:     ${GRAPH_TOOL_LIB_DIR}")

add_compile_definitions(GRAPH_TOOL)

# ---------------------------------------------------------------------------
# Find Boost (Python + program_options)
# ---------------------------------------------------------------------------
string(REPLACE "." "" PYTHON_VERSION_NO_DOT
       "${Python3_VERSION_MAJOR}${Python3_VERSION_MINOR}")
message(STATUS "Looking for boost_python${PYTHON_VERSION_NO_DOT}")

set(BOOST_PYTHON_LIBRARY_NAME "boost_python${PYTHON_VERSION_NO_DOT}")
find_library(BOOST_PYTHON_LIB
    NAMES ${BOOST_PYTHON_LIBRARY_NAME}
    HINTS ${CMAKE_PREFIX_PATH}/lib ${Python3_LIBRARY_DIRS}
)
if(BOOST_PYTHON_LIB)
    message(STATUS "Boost.Python: ${BOOST_PYTHON_LIB}")
else()
    message(FATAL_ERROR "Could not find ${BOOST_PYTHON_LIBRARY_NAME}")
endif()

find_library(BOOST_PO_LIB
    NAMES boost_program_options
    HINTS ${CMAKE_PREFIX_PATH}/lib
)
if(BOOST_PO_LIB)
    message(STATUS "Boost.ProgramOptions: ${BOOST_PO_LIB}")
else()
    message(FATAL_ERROR "Could not find boost_program_options")
endif()

find_package(Boost REQUIRED)
if(Boost_FOUND)
    add_compile_definitions(BOOST_LOG_DYN_LINK=1)
    add_compile_definitions(BOOST)
    include_directories(${Boost_INCLUDE_DIRS})
    message(STATUS "Boost ${Boost_VERSION} at ${Boost_INCLUDE_DIRS}")
else()
    message(FATAL_ERROR "Boost not found!")
endif()

# ===================================================================
# Target 1: reinsertion  (standalone subprocess binary, C++11)
# ===================================================================
add_executable(reinsertion reinsertion.cpp)

set_target_properties(reinsertion PROPERTIES
    CXX_STANDARD 11
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS ON            # gnu++11
)
target_compile_options(reinsertion PRIVATE
    -O3 -march=native -Wall -Wno-deprecated -fpermissive
    $<$<CONFIG:Debug>:-g -O0>
)
target_include_directories(reinsertion PRIVATE ${Boost_INCLUDE_DIRS})
target_link_libraries(reinsertion PRIVATE ${BOOST_PO_LIB})

# RPATH so the binary finds libboost at runtime
set_target_properties(reinsertion PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "${CMAKE_PREFIX_PATH}/lib"
)

# ===================================================================
# Target 2: libreinsertion_gt.so  (Boost.Python module, C++23)
# ===================================================================
add_library(libreinsertion_gt MODULE reinsertion_module.cpp)

set_target_properties(libreinsertion_gt PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS ON
    PREFIX ""
    SUFFIX ".so"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_options(libreinsertion_gt PRIVATE
    -O3 -march=native -Wall -pthread
    -DBOOST_ALLOW_DEPRECATED_HEADERS
    "SHELL:-include ${GRAPH_TOOL_CORE_INCLUDE_DIR}/visibility.hh"
    $<$<CONFIG:Debug>:-g -O0>
)
target_include_directories(libreinsertion_gt PRIVATE
    ${GRAPH_TOOL_INCLUDE_DIR}
)

# Platform-specific linking
if(APPLE)
    set(PYTHON_LIB_DIR "${CONDA_PREFIX}/lib")
    set_target_properties(libreinsertion_gt PROPERTIES
        MACOSX_RPATH ON
        BUILD_WITH_INSTALL_RPATH ON
        INSTALL_RPATH "@loader_path;${PYTHON_LIB_DIR};${Boost_LIBRARY_DIRS};${GRAPH_TOOL_LIB_DIR}"
        LINK_FLAGS "-undefined dynamic_lookup"
    )
    target_link_libraries(libreinsertion_gt PRIVATE ${BOOST_PYTHON_LIB})

elseif(UNIX)
    set(PYTHON_LIB_DIR "${CONDA_PREFIX}/lib")
    set_target_properties(libreinsertion_gt PROPERTIES
        BUILD_WITH_INSTALL_RPATH ON
        INSTALL_RPATH "$ORIGIN:${PYTHON_LIB_DIR}:${Boost_LIBRARY_DIRS}:${GRAPH_TOOL_LIB_DIR}"
        LINK_FLAGS "-Wl,--allow-shlib-undefined"
    )
    target_link_libraries(libreinsertion_gt PRIVATE ${BOOST_PYTHON_LIB})

elseif(WIN32)
    find_library(GRAPH_TOOL_CORE_LIB
        NAMES graph_tool_core
        HINTS ${GRAPH_TOOL_LIB_DIR}
        NO_DEFAULT_PATH
    )
    target_link_libraries(libreinsertion_gt PRIVATE
        ${BOOST_PYTHON_LIB}
        ${Python3_LIBRARIES}
        ${GRAPH_TOOL_CORE_LIB}
    )
endif()

# ===================================================================
# Installation (scikit-build-core, see the CMakeLists.txt in the root)
# ===================================================================
if(SKBUILD)
    install(TARGETS libreinsertion_gt LIBRARY DESTINATION network_dismantling/greedy_reinsertion)
    install(TARGETS reinsertion RUNTIME DESTINATION network_dismantling/greedy_reinsertion)
endif()
