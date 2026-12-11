// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026, Diamond Light Source
//
// fft_decomp: separate noa's FFT speed from its per-call costs.
//
//   fft_decomp <out.jsonl> [threads_n] [--batched-only]
//
// The benchmark's oracle times noa's allocating FFT API on MANAGED arrays (as the oracle allocates). This program
// times the same transforms through progressively thinner layers, so that each per-call cost shows up as the
// difference between two neighbouring variants:
//
//   CPU (1 thread and threads_n):
//     noa_alloc        nf::r2c(x) / nf::c2r(x, shape): output allocated per call (the oracle's path)
//     noa_prealloc     nf::r2c(x, out): output allocated once
//     noa_prealloc_nonorm  the same with Norm::NONE (r2c only): isolates noa's separate normalisation pass
//     fftw_est_capped  FFTW, FFTW_ESTIMATE, planned once, noa's thread count (its rule since f3ef9250; before that
//                      commit, IMOD's heuristic capped at 8 -- results older than it used that)
//     fftw_est         FFTW, FFTW_ESTIMATE, planned once, threads_n threads
//     fftw_measure     FFTW, FFTW_MEASURE, planned once, threads_n threads
//     plan_est         the time to create an FFTW_ESTIMATE plan (what noa does on every call)
//   GPU (when built with CUDA):
//     noa_alloc_managed / noa_prealloc_managed   arrays in MANAGED (unified) memory, as the oracle has them
//     noa_alloc_device  / noa_prealloc_device    arrays in DEFAULT (device) memory
//
// Each variant: 3 warm-up calls, 20 timed calls, each followed by a synchronisation; one JSON line with all times.
// c2r variants overwrite their input on some paths; the values are irrelevant to the timing and are not checked.

#include <fftw3/fftw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <noa/Session.hpp>
#include <noa/Runtime.hpp>
#include <noa/FFT.hpp>

using namespace noa::types;
namespace nf = noa::fft;

namespace {
    constexpr int WARMUP = 3;
    constexpr int REPEAT = 20;

    std::ofstream g_out;

    void emit(const std::string& variant, const std::string& op, const std::string& device, int threads,
              const Shape4& shape, int rank, const std::vector<double>& times) {
        std::vector<double> sorted = times;
        std::sort(sorted.begin(), sorted.end());
        const double median = sorted[sorted.size() / 2];
        g_out << std::setprecision(9) << "{\"variant\": \"" << variant << "\", \"op\": \"" << op
              << "\", \"device\": \"" << device << "\", \"threads\": " << threads << ", \"rank\": " << rank
              << ", \"shape\": [" << shape[0] << ", " << shape[1] << ", " << shape[2] << ", " << shape[3]
              << "], \"median_s\": " << median << ", \"times_s\": [";
        for (size_t i = 0; i < times.size(); ++i)
            g_out << (i ? ", " : "") << times[i];
        g_out << "]}\n" << std::flush;
        std::cout << variant << ' ' << op << ' ' << device << " t" << threads << ' ' << shape << ' '
                  << median * 1e3 << " ms\n" << std::flush;
    }

    std::vector<double> time_it(const std::function<void()>& call) {
        using clock = std::chrono::steady_clock;
        for (int i = 0; i < WARMUP; ++i)
            call();
        std::vector<double> times;
        for (int i = 0; i < REPEAT; ++i) {
            const auto t0 = clock::now();
            call();
            times.push_back(std::chrono::duration<double>(clock::now() - t0).count());
        }
        return times;
    }

    // noa's thread rule (src/noa/fft/cpu/Plan.cpp, suggest_n_threads_, since f3ef9250), reproduced to plan FFTW as noa
    // does: ~2^17 elements per thread in 2-D, 2^16 in 3-D, batch included, at most 8 for non-smooth sizes.
    int noa_fftw_threads(const Shape4& shape, int rank, int max_threads) {
        if (max_threads <= 1)
            return 1;
        const double n = static_cast<double>(shape[0] * shape[1] * shape[2] * shape[3]);
        const int suggested = std::max(static_cast<int>(std::min(n / (rank == 3 ? 65536. : 131072.), 1024.)), 1);
        return std::min(suggested, max_threads); // every shape benchmarked here is a power of two
    }

    // Raw FFTW on the same buffers, planned once.
    void bench_fftw(const std::string& variant, unsigned flags, int threads, const Shape4& shape, int rank,
                    f32* real, c32* cplx) {
        int n[3];
        for (int i = 0; i < rank; ++i)
            n[i] = static_cast<int>(shape[4 - rank + i]);
        auto* c = reinterpret_cast<fftwf_complex*>(cplx);
        const int batch = static_cast<int>(shape[0]);
        const int idist = static_cast<int>(shape[1] * shape[2] * shape[3]);
        const int odist = static_cast<int>(shape.rfft()[1] * shape.rfft()[2] * shape.rfft()[3]);
        fftwf_plan_with_nthreads(threads);
        // FFTW_MEASURE overwrites the arrays while planning; they are only timing buffers here.
        fftwf_plan fwd = fftwf_plan_many_dft_r2c(rank, n, batch, real, nullptr, 1, idist, c, nullptr, 1, odist,
                                                 flags | FFTW_PRESERVE_INPUT);
        fftwf_plan bwd = fftwf_plan_many_dft_c2r(rank, n, batch, c, nullptr, 1, odist, real, nullptr, 1, idist, flags);
        emit(variant, "r2c", "cpu", threads, shape, rank, time_it([&] { fftwf_execute(fwd); }));
        emit(variant, "c2r", "cpu", threads, shape, rank, time_it([&] { fftwf_execute(bwd); }));
        fftwf_destroy_plan(fwd);
        fftwf_destroy_plan(bwd);
    }

    void bench_cpu(const Shape4& shape, int rank, int threads) {
        const auto device = Device("cpu");
        noa::Session::set_thread_limit(threads);
        noa::Stream::current(device).set_thread_limit(threads);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        const auto x = noa::random(noa::Uniform{-1.f, 1.f}, shape, options);
        auto spectrum = noa::empty<c32>(shape.rfft(), options);
        auto real = noa::empty<f32>(shape, options);
        nf::r2c(x, spectrum, {.rank = static_cast<usize>(rank)});
        spectrum.eval();

        const nf::FFTOptions opt{.rank = static_cast<usize>(rank)};
        emit("noa_alloc", "r2c", "cpu", threads, shape, rank,
             time_it([&] { auto o = nf::r2c(x, opt); o.eval(); }));
        emit("noa_prealloc", "r2c", "cpu", threads, shape, rank,
             time_it([&] { nf::r2c(x, spectrum, opt); spectrum.eval(); }));
        const nf::FFTOptions opt_nonorm{.rank = static_cast<usize>(rank), .norm = nf::Norm::NONE};
        emit("noa_prealloc_nonorm", "r2c", "cpu", threads, shape, rank,
             time_it([&] { nf::r2c(x, spectrum, opt_nonorm); spectrum.eval(); }));
        emit("noa_alloc", "c2r", "cpu", threads, shape, rank,
             time_it([&] { auto o = nf::c2r(spectrum, shape, opt); o.eval(); }));
        emit("noa_prealloc", "c2r", "cpu", threads, shape, rank,
             time_it([&] { nf::c2r(spectrum, real, opt); real.eval(); }));

        // Raw FFTW on separate buffers (noa's arrays stay untouched).
        auto rbuf = noa::empty<f32>(shape, ArrayOption(device));
        auto cbuf = noa::empty<c32>(shape.rfft(), ArrayOption(device));
        noa::copy(x, rbuf);
        rbuf.eval();
        bench_fftw("fftw_est_capped", FFTW_ESTIMATE, noa_fftw_threads(shape, rank, threads), shape, rank,
                   rbuf.get(), cbuf.get());
        if (threads > 1)
            bench_fftw("fftw_est", FFTW_ESTIMATE, threads, shape, rank, rbuf.get(), cbuf.get());
        bench_fftw("fftw_measure", FFTW_MEASURE, threads, shape, rank, rbuf.get(), cbuf.get());

        // Plan creation alone, as noa does it on every call (FFTW_ESTIMATE, wisdom already present).
        int n[3];
        for (int i = 0; i < rank; ++i)
            n[i] = static_cast<int>(shape[4 - rank + i]);
        fftwf_plan_with_nthreads(noa_fftw_threads(shape, rank, threads));
        const int batch = static_cast<int>(shape[0]);
        const int idist = static_cast<int>(shape[1] * shape[2] * shape[3]);
        const int odist = static_cast<int>(shape.rfft()[1] * shape.rfft()[2] * shape.rfft()[3]);
        emit("plan_est", "r2c", "cpu", threads, shape, rank, time_it([&] {
            fftwf_plan p = fftwf_plan_many_dft_r2c(rank, n, batch, rbuf.get(), nullptr, 1, idist,
                                                   reinterpret_cast<fftwf_complex*>(cbuf.get()), nullptr, 1, odist,
                                                   FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
            fftwf_destroy_plan(p);
        }));
    }

    void bench_gpu(const Shape4& shape, int rank) {
        const auto device = Device("gpu");
        const nf::FFTOptions opt{.rank = static_cast<usize>(rank)};
        for (auto [name, alloc]: {std::pair{"managed", Allocator::MANAGED}, std::pair{"device", Allocator::DEFAULT}}) {
            const auto options = ArrayOption(device, alloc);
            const auto x = noa::random(noa::Uniform{-1.f, 1.f}, shape, options);
            auto spectrum = noa::empty<c32>(shape.rfft(), options);
            auto real = noa::empty<f32>(shape, options);
            nf::r2c(x, spectrum, opt);
            spectrum.eval();
            const std::string sfx = name;
            emit("noa_alloc_" + sfx, "r2c", "gpu", 0, shape, rank,
                 time_it([&] { auto o = nf::r2c(x, opt); o.eval(); }));
            emit("noa_prealloc_" + sfx, "r2c", "gpu", 0, shape, rank,
                 time_it([&] { nf::r2c(x, spectrum, opt); spectrum.eval(); }));
            emit("noa_alloc_" + sfx, "c2r", "gpu", 0, shape, rank,
                 time_it([&] { auto o = nf::c2r(spectrum, shape, opt); o.eval(); }));
            emit("noa_prealloc_" + sfx, "c2r", "gpu", 0, shape, rank,
                 time_it([&] { nf::c2r(spectrum, real, opt); real.eval(); }));
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: fft_decomp <out.jsonl> [threads_n]\n";
        return 2;
    }
    g_out.open(argv[1]);
    const int threads_n = argc > 2 ? std::stoi(argv[2]) : 12;
    noa::Session::set_gpu_lazy_loading();
    fftwf_init_threads(); // the raw FFTW variants plan with threads; noa initialises them lazily (idempotent)
    const bool batched_only = argc > 3 and std::string(argv[3]) == "--batched-only";
    std::vector<std::pair<Shape4, int>> shapes{{{16, 1, 512, 512}, 2}, {{64, 1, 128, 128}, 2}};
    if (not batched_only)
        shapes.insert(shapes.begin(), {{{1, 1, 1024, 1024}, 2}, {{1, 1, 4096, 4096}, 2}, {{1, 128, 128, 128}, 3},
                                       {{1, 256, 256, 256}, 3}});
    try {
        for (const auto& [shape, rank]: shapes) {
            bench_cpu(shape, rank, 1);
            bench_cpu(shape, rank, threads_n);
            if (Device::is_any_gpu())
                bench_gpu(shape, rank);
        }
    } catch (const std::exception& e) {
        std::cerr << "fft_decomp: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
