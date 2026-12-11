# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
#
# Builds fft_decomp against the noa library in this repository (same pattern as python/oracle).
#   cmake -S benchmarks/cpp -B <build> -G Ninja -DNOA_ENABLE_CUDA=ON|OFF [-C <offline cache>]
#   cmake --build <build> --target fft_decomp
cmake_minimum_required(VERSION 3.30)
project(noa_fft_decomp LANGUAGES CXX)

set(NOA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NOA_BUILD_BENCHS OFF CACHE BOOL "" FORCE)
option(NOA_ENABLE_CUDA "Build with noa's CUDA backend" OFF)
if (NOA_ENABLE_CUDA)
    enable_language(CUDA)
endif ()

set(NOA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_subdirectory("${NOA_ROOT}" noa)

if (NOA_ENABLE_CUDA)
    set_source_files_properties(fft_decomp.cpp PROPERTIES LANGUAGE CUDA)
endif ()
add_executable(fft_decomp fft_decomp.cpp)
target_link_libraries(fft_decomp PRIVATE noa::noa FFTW3::fftw3f)
if (NOA_ENABLE_CUDA)
    set_target_properties(fft_decomp PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif ()

# fft_threads: raw FFTW thread sweep (calls no noa code; links the same FFTW build noa uses).
add_executable(fft_threads fft_threads.cpp)
target_link_libraries(fft_threads PRIVATE noa::noa FFTW3::fftw3f)   # noa::noa only for its OpenMP/FFTW link flags
