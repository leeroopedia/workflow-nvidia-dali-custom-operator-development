# Top-level CMakeLists.txt for building all custom DALI operators.
#
# Usage:
#   mkdir build && cd build
#   cmake ../build_system
#   make -j$(nproc)
#
# This will produce shared libraries in the build directory that can be loaded
# into a DALI pipeline via nvidia.dali.plugin_manager.load_library().

cmake_minimum_required(VERSION 3.25.2)
set(CMAKE_CUDA_ARCHITECTURES "80;90" CACHE STRING "CUDA architectures to target")

project(dali_custom_operators LANGUAGES CUDA CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include_directories(SYSTEM "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")

# ---------------------------------------------------------------------------
# Discover DALI paths from the installed Python package
# ---------------------------------------------------------------------------
execute_process(
        COMMAND python -c "import nvidia.dali as dali; print(dali.sysconfig.get_lib_dir())"
        OUTPUT_VARIABLE DALI_LIB_DIR)
string(STRIP ${DALI_LIB_DIR} DALI_LIB_DIR)

execute_process(
        COMMAND python -c "import nvidia.dali as dali; print(\" \".join(dali.sysconfig.get_compile_flags()))"
        OUTPUT_VARIABLE DALI_COMPILE_FLAGS)
string(STRIP ${DALI_COMPILE_FLAGS} DALI_COMPILE_FLAGS)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${DALI_COMPILE_FLAGS}")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${DALI_COMPILE_FLAGS}")
link_directories("${DALI_LIB_DIR}")

# ---------------------------------------------------------------------------
# NaiveHistogram operator (GPU)
# ---------------------------------------------------------------------------
set(NAIVE_HIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/operators/naive_histogram")
add_library(naivehistogram SHARED
        ${NAIVE_HIST_DIR}/naive_histogram.cc
        ${NAIVE_HIST_DIR}/naive_histogram.cu)
target_link_libraries(naivehistogram dali)

# ---------------------------------------------------------------------------
# CustomCopy operator (CPU)
# ---------------------------------------------------------------------------
set(CUSTOM_COPY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/operators/custom_copy")
add_library(customcopy SHARED
        ${CUSTOM_COPY_DIR}/custom_copy.cc)
target_link_libraries(customcopy dali)

message(STATUS "DALI lib dir: ${DALI_LIB_DIR}")
message(STATUS "DALI compile flags: ${DALI_COMPILE_FLAGS}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
