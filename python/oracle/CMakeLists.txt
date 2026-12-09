# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
#
# Builds noa_oracle against the noa library in this repository.
#   cmake -S python/oracle -B <build> -G Ninja -DNOA_ENABLE_CUDA=OFF [-C <offline cache>]
#   cmake --build <build> --target noa_oracle
cmake_minimum_required(VERSION 3.30)
project(noa_oracle LANGUAGES CXX)

set(NOA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NOA_BUILD_BENCHS OFF CACHE BOOL "" FORCE)
option(NOA_ENABLE_CUDA "Build the oracle with noa's CUDA backend" OFF)
if (NOA_ENABLE_CUDA)
    # A language must be enabled in the top-level directory of every target that uses it.
    enable_language(CUDA)
endif ()

set(NOA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_subdirectory("${NOA_ROOT}" noa)
include("${NOA_ROOT}/cmake/ext/yaml-cpp.cmake")

if (NOA_ENABLE_CUDA)
    # noa instantiates its CUDA kernels in the translation unit that calls them (as its tests do).
    set_source_files_properties(noa_oracle.cpp PROPERTIES LANGUAGE CUDA)
endif ()

add_executable(noa_oracle noa_oracle.cpp)
target_link_libraries(noa_oracle PRIVATE noa::noa yaml-cpp::yaml-cpp)
if (NOA_ENABLE_CUDA)
    set_target_properties(noa_oracle PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif ()
