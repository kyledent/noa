// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026, Diamond Light Source
//
// fft_threads: how many threads each FFT size wants, to set noa's FFTW thread heuristic from measurements.
//
//   fft_threads <out.jsonl> [max_threads=16]
//
// For every shape and every thread count in {1, 2, 3, 4, 6, 8, 12, 16} (up to max_threads), single-precision
// out-of-place r2c and c2r, FFTW_ESTIMATE (noa's planner flag), two variants:
//   exec       plan once, time fftwf_execute alone;
//   plan_exec  plan, execute and destroy on every call, as noa does (its per-call cost includes the plan).
// Buffers come from fftwf_malloc. Each variant: 3 warm-up calls, 15 timed calls; one JSON line with all times.
// The shapes include sizes that are not products of small primes, since noa caps those lower (4 threads, not 8).

#include <fftw3/fftw3.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
    constexpr int WARMUP = 3;
    constexpr int REPEAT = 15;
    std::ofstream g_out;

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

    void emit(const std::string& variant, const std::string& op, const std::vector<int>& n, int threads,
              const std::vector<double>& times) {
        std::vector<double> sorted = times;
        std::sort(sorted.begin(), sorted.end());
        const double median = sorted[sorted.size() / 2];
        g_out << std::setprecision(9) << "{\"variant\": \"" << variant << "\", \"op\": \"" << op
              << "\", \"rank\": " << n.size() << ", \"shape\": [";
        for (size_t i = 0; i < n.size(); ++i)
            g_out << (i ? ", " : "") << n[i];
        g_out << "], \"threads\": " << threads << ", \"median_s\": " << median << ", \"times_s\": [";
        for (size_t i = 0; i < times.size(); ++i)
            g_out << (i ? ", " : "") << times[i];
        g_out << "]}\n" << std::flush;
        std::cout << variant << ' ' << op << ' ' << n[0] << "^" << n.size() << " t" << threads << ' '
                  << median * 1e3 << " ms\n" << std::flush;
    }

    void bench_shape(const std::vector<int>& n, int max_threads) {
        const int rank = static_cast<int>(n.size());
        size_t n_real = 1;
        for (int v: n)
            n_real *= static_cast<size_t>(v);
        const size_t n_cplx = n_real / static_cast<size_t>(n.back()) * static_cast<size_t>(n.back() / 2 + 1);
        auto* real = fftwf_alloc_real(n_real);
        auto* cplx = fftwf_alloc_complex(n_cplx);
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (size_t i = 0; i < n_real; ++i)
            real[i] = dist(rng);
        std::memset(cplx, 0, n_cplx * sizeof(fftwf_complex));

        for (int t: {1, 2, 3, 4, 6, 8, 12, 16}) {
            if (t > max_threads)
                break;
            fftwf_plan_with_nthreads(t);
            fftwf_plan fwd = fftwf_plan_dft_r2c(rank, n.data(), real, cplx, FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
            fftwf_plan bwd = fftwf_plan_dft_c2r(rank, n.data(), cplx, real, FFTW_ESTIMATE);
            emit("exec", "r2c", n, t, time_it([&] { fftwf_execute(fwd); }));
            emit("exec", "c2r", n, t, time_it([&] { fftwf_execute(bwd); }));
            fftwf_destroy_plan(fwd);
            fftwf_destroy_plan(bwd);
            emit("plan_exec", "r2c", n, t, time_it([&] {
                fftwf_plan p = fftwf_plan_dft_r2c(rank, n.data(), real, cplx, FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
                fftwf_execute(p);
                fftwf_destroy_plan(p);
            }));
            emit("plan_exec", "c2r", n, t, time_it([&] {
                fftwf_plan p = fftwf_plan_dft_c2r(rank, n.data(), cplx, real, FFTW_ESTIMATE);
                fftwf_execute(p);
                fftwf_destroy_plan(p);
            }));
        }
        fftwf_free(real);
        fftwf_free(cplx);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: fft_threads <out.jsonl> [max_threads]\n";
        return 2;
    }
    g_out.open(argv[1]);
    const int max_threads = argc > 2 ? std::stoi(argv[2]) : 16;
    fftwf_init_threads();
    const std::vector<std::vector<int>> shapes{
        {64, 64}, {128, 128}, {256, 256}, {512, 512}, {1024, 1024}, {2048, 2048}, {4096, 4096},
        {32, 32, 32}, {64, 64, 64}, {128, 128, 128}, {192, 192, 192}, {256, 256, 256},
        // not products of small primes (noa's "slow" shapes)
        {1021, 1021}, {127, 127, 127},
    };
    for (const auto& n: shapes)
        bench_shape(n, max_threads);
    return 0;
}
