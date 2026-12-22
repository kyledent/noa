// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026, Diamond Light Source
//
// noa_oracle: call one noa function on arrays read from MRC files and write the result to MRC files.
// It exists so that the Python port can be compared with the C++ library itself.
//
//   noa_oracle <spec.json>
//
// The spec is a JSON object (parsed as YAML, of which JSON is a subset):
//   {"op": "fft.remap", "device": "cpu", "inputs": ["in.mrc"], "outputs": ["out.mrc"], ...op arguments...}
// Arrays travel as 4-D BDHW, float32 (MRC mode 2) or complex64 (MRC mode 4). Every "shape" in a spec is a
// list of four integers. See README.md for the operations and their arguments.
//
// Timing mode: with "repeat" > 0 in the spec, the operation is called "warmup" + "repeat" more times after the
// outputs have been written, and the wall time of each repeat is written to "<first output>.timing.json".

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <yaml-cpp/yaml.h>

#include <noa/Session.hpp>
#include <noa/Runtime.hpp>
#include <noa/FFT.hpp>
#include <noa/IO.hpp>
#include <noa/Signal.hpp>
#include <noa/Xform.hpp>

namespace {
    using namespace ::noa::types;
    namespace nf = ::noa::fft;
    namespace ns = ::noa::signal;
    namespace nx = ::noa::xform;
    namespace fs = std::filesystem;

    struct Call {
        YAML::Node spec;
        ArrayOption options;
        std::string device{"cpu"};
        i32 threads{1};
        // "output": "preallocate" allocates the output once, before the timed calls, and every call writes into
        // it through the function's out-parameter form. The default allocates a new output in every call.
        bool preallocate{false};
        mutable bool used_preallocated{false};
        mutable std::tuple<std::optional<Array<f32, 4>>, std::optional<Array<c32, 4>>> preallocated;

        // The array a timed call writes its result into.
        template<typename T>
        [[nodiscard]] auto out(const Shape4& shape) const -> Array<T, 4> {
            if (not preallocate)
                return noa::empty<T>(shape, options);
            used_preallocated = true;
            auto& cached = std::get<std::optional<Array<T, 4>>>(preallocated);
            if (not cached)
                cached = noa::empty<T>(shape, options);
            else if (cached->shape() != shape)
                throw std::runtime_error("a preallocated output cannot serve two shapes");
            return *cached;
        }

        [[nodiscard]] auto shape(const char* key) const -> Shape4 {
            const auto v = spec[key].as<std::vector<isize>>();
            if (v.size() != 4)
                throw std::runtime_error(std::string(key) + " should have four entries (BDHW)");
            return Shape4{v[0], v[1], v[2], v[3]};
        }
        [[nodiscard]] auto rank() const -> usize { return spec["rank"] ? spec["rank"].as<usize>() : usize{0}; }
        [[nodiscard]] auto input(usize i) const -> fs::path { return spec["inputs"][i].as<std::string>(); }
        [[nodiscard]] auto output(usize i) const -> fs::path { return spec["outputs"][i].as<std::string>(); }
        [[nodiscard]] auto is_complex() const -> bool {
            return spec["dtype"] and spec["dtype"].as<std::string>() == "c32";
        }
        [[nodiscard]] auto norm() const -> nf::Norm {
            const auto name = spec["norm"] ? spec["norm"].as<std::string>() : std::string("forward");
            if (name == "forward") return nf::Norm::FORWARD;
            if (name == "ortho") return nf::Norm::ORTHO;
            if (name == "backward") return nf::Norm::BACKWARD;
            if (name == "none") return nf::Norm::NONE;
            throw std::runtime_error("unknown norm: " + name);
        }

        // Reads a file and gives it the BDHW shape the caller states, which an MRC header cannot always carry.
        template<typename T>
        [[nodiscard]] auto read(usize i, const Shape4& physical_shape) const -> Array<T, 4> {
            auto data = noa::read_image<T, 4>(input(i), {}, options).data;
            return std::move(data).reshape(physical_shape);
        }
    };

    // Runs `compute(prepare())`, writes its result to the first output and, in timing mode, calls it again
    // "warmup" + "repeat" times. Only `compute` is timed, followed by a synchronisation of the result's
    // stream, so that asynchronous (GPU) work is finished inside the timed region. `prepare` is called before
    // every call, untimed and synchronised: it is where an operation that destroys its input gets a fresh copy.
    // File I/O is never timed.
    template<typename Prepare, typename Compute>
    void execute(const Call& call, Prepare&& prepare, Compute&& compute) {
        using clock = std::chrono::steady_clock;
        const auto timed_call = [&](f64& seconds) {
            decltype(auto) argument = prepare(); // a reference to the input, or a fresh copy
            argument.eval();
            const auto start = clock::now();
            auto output = compute(argument);
            output.eval();
            seconds = std::chrono::duration<f64>(clock::now() - start).count();
            return output;
        };

        f64 first_call{};
        const auto output = timed_call(first_call);
        noa::write_image(output, call.output(0));

        const auto warmup = call.spec["warmup"] ? call.spec["warmup"].as<i32>() : 0;
        const auto repeat = call.spec["repeat"] ? call.spec["repeat"].as<i32>() : 0;
        if (repeat <= 0)
            return;
        f64 seconds{};
        for (i32 i{}; i < warmup; ++i)
            timed_call(seconds);
        std::vector<f64> times;
        for (i32 i{}; i < repeat; ++i) {
            timed_call(seconds);
            times.push_back(seconds);
        }

        auto sidecar = call.output(0);
        sidecar += ".timing.json";
        std::ofstream file(sidecar);
        if (not file)
            throw std::runtime_error("cannot write " + sidecar.string());
        file << std::setprecision(9)
             << "{\"op\": \"" << call.spec["op"].as<std::string>() << "\", "
             << "\"device\": \"" << call.device << "\", "
             << "\"threads\": " << call.threads << ", "
             << "\"warmup\": " << warmup << ", "
             << "\"repeat\": " << repeat << ", "
             << "\"first_call_s\": " << first_call << ", "
             << "\"times_s\": [";
        for (usize i{}; i < times.size(); ++i)
            file << (i ? ", " : "") << times[i];
        file << "]}\n";
    }

    // For the operations that leave their input intact: the same array is passed to every call.
    template<typename Input, typename Compute>
    void execute_on(const Call& call, const Input& input, Compute&& compute) {
        execute(call, [&]() -> const Input& { return input; }, compute);
    }

    template<typename T>
    void fft_remap(const Call& call) {
        const auto layout = nf::Layout::from_string(call.spec["layout"].as<std::string>());
        const auto shape = call.shape("shape");
        const auto input = call.read<T>(0, layout.is_fx2xx() ? shape : shape.rfft());
        execute_on(call, input, [&](const auto& x) -> Array<T, 4> {
            if (not call.preallocate)
                return nf::remap(layout, x, shape, {.rank = call.rank()});
            auto output = call.out<T>(layout.is_xx2fx() ? shape : shape.rfft());
            nf::remap(layout, x, output, shape, {.rank = call.rank()});
            return output;
        });
    }

    template<typename T>
    void fft_resize(const Call& call) {
        const auto layout = nf::Layout::from_string(call.spec["layout"].as<std::string>());
        const auto input_shape = call.shape("input_shape");
        const auto output_shape = call.shape("output_shape");
        const auto options = nf::ResizeOptions{
            .rank = call.rank(),
            .correct_nyquist = call.spec["correct_nyquist"] and call.spec["correct_nyquist"].as<bool>(),
        };
        const auto input = call.read<T>(0, layout.is_fx2xx() ? input_shape : input_shape.rfft());
        if (layout.has_layout_change())
            throw std::runtime_error("fft.resize: the layout should be h, hc, f or fc");
        // The layout is a template argument in noa.
        execute_on(call, input, [&](const auto& x) -> Array<T, 4> {
            if (call.preallocate) {
                auto output = call.out<T>(layout.is_fx2xx() ? output_shape : output_shape.rfft());
                if (layout == nf::Layout::H2H)
                    nf::resize<"h2h">(x, input_shape, output, output_shape, options);
                else if (layout == nf::Layout::HC2HC)
                    nf::resize<"hc2hc">(x, input_shape, output, output_shape, options);
                else if (layout == nf::Layout::F2F)
                    nf::resize<"f2f">(x, input_shape, output, output_shape, options);
                else
                    nf::resize<"fc2fc">(x, input_shape, output, output_shape, options);
                return output;
            }
            if (layout == nf::Layout::H2H)
                return nf::resize<"h2h">(x, input_shape, output_shape, options);
            if (layout == nf::Layout::HC2HC)
                return nf::resize<"hc2hc">(x, input_shape, output_shape, options);
            if (layout == nf::Layout::F2F)
                return nf::resize<"f2f">(x, input_shape, output_shape, options);
            return nf::resize<"fc2fc">(x, input_shape, output_shape, options);
        });
    }

    void fft_r2c(const Call& call) {
        const auto input = call.read<f32>(0, call.shape("shape"));
        execute_on(call, input, [&](const auto& x) {
            if (not call.preallocate)
                return nf::r2c(x, {.rank = call.rank(), .norm = call.norm()});
            auto output = call.out<c32>(x.shape().rfft());
            nf::r2c(x, output, {.rank = call.rank(), .norm = call.norm()});
            return output;
        });
    }

    void fft_c2r(const Call& call) {
        const auto shape = call.shape("shape");
        const auto input = call.read<c32>(0, shape.rfft());
        // A multidimensional c2r destroys its input (FFTW, cuFFT): give every call a fresh copy, untimed.
        execute(
            call,
            [&] { return input.copy(); },
            [&](const auto& x) {
                if (not call.preallocate)
                    return nf::c2r(x, shape, {.rank = call.rank(), .norm = call.norm()});
                auto output = call.out<f32>(shape);
                nf::c2r(x, output, {.rank = call.rank(), .norm = call.norm()});
                return output;
            }
        );
    }

    void fft_c2c(const Call& call) {
        const auto input = call.read<c32>(0, call.shape("shape"));
        const auto sign = call.spec["sign"].as<i32>() < 0 ? nf::Sign::FORWARD : nf::Sign::BACKWARD;
        execute_on(call, input, [&](const auto& x) {
            if (not call.preallocate)
                return nf::c2c(x, sign, {.rank = call.rank(), .norm = call.norm()});
            auto output = call.out<c32>(x.shape());
            nf::c2c(x, output, sign, {.rank = call.rank(), .norm = call.norm()});
            return output;
        });
    }

    // -- signal and xform ---------------------------------------------------------------------------------
    // The layout is a template argument of these functions. The oracle fixes it to "h" (the half transform, as
    // r2c writes it) for the spectrum operations; the other layouts are remaps of it, which fft.remap covers.

    // For the operations that generate their output from parameters alone.
    struct Nothing {
        void eval() const {}
    };
    template<typename Compute>
    void execute_generate(const Call& call, Compute&& compute) {
        execute(call, [] { return Nothing{}; }, [&](const Nothing&) { return compute(); });
    }

    [[nodiscard]] auto f64_or(const Call& call, const char* key, f64 fallback) -> f64 {
        return call.spec[key] ? call.spec[key].as<f64>() : fallback;
    }

    // With an input the spectrum is multiplied by the CTF; without, the CTF itself is written.
    template<typename CTF>
    void apply_ctf(const Call& call, const CTF& ctf) {
        const auto shape = call.shape("shape");
        const auto fill = [&](const auto& input, const auto& output) {
            // Chosen at compile time: each function only accepts its own kind of CTF.
            if constexpr (std::is_same_v<CTF, ns::CTFIsotropic<f64>>)
                ns::ctf_isotropic<"h2h">(input, output, shape, ctf, {.rank = call.rank()});
            else
                ns::ctf_anisotropic<"h2h">(input, output, shape, ctf, {.rank = call.rank()});
        };
        if (call.spec["inputs"] and call.spec["inputs"].size() > 0) {
            const auto input = call.read<c32>(0, shape.rfft());
            execute_on(call, input, [&](const auto& x) {
                auto output = call.out<c32>(shape.rfft());
                fill(x, output);
                return output;
            });
        } else {
            execute_generate(call, [&] {
                auto output = call.out<f32>(shape.rfft());
                fill(noa::Empty{}, output);
                return output;
            });
        }
    }

    void signal_ctf_isotropic(const Call& call) {
        const auto ctf = ns::CTFIsotropic<f64>(
            call.spec["pixel_size"].as<f64>(), call.spec["defocus"].as<f64>(), call.spec["voltage"].as<f64>(),
            call.spec["amplitude"].as<f64>(), call.spec["cs"].as<f64>(), f64_or(call, "phase_shift", 0),
            f64_or(call, "bfactor", 0), f64_or(call, "scale", 1));
        apply_ctf(call, ctf);
    }

    void signal_ctf_anisotropic(const Call& call) {
        const auto pixel_size = call.spec["pixel_size"].as<std::vector<f64>>(); // height, width
        const auto defocus = call.spec["defocus"].as<std::vector<f64>>(); // value, astigmatism, angle (rad)
        const auto ctf = ns::CTFAnisotropic<f64>(
            Vec<f64, 2>{pixel_size.at(0), pixel_size.at(1)},
            ns::DefocusAstigmatic<f64>{defocus.at(0), defocus.at(1), defocus.at(2)},
            call.spec["voltage"].as<f64>(), call.spec["amplitude"].as<f64>(), call.spec["cs"].as<f64>(),
            f64_or(call, "phase_shift", 0), f64_or(call, "bfactor", 0), f64_or(call, "scale", 1));
        apply_ctf(call, ctf);
    }

    // kind: 0 lowpass, 1 highpass, 2 bandpass. As for the CTF, an input is filtered, no input gives the filter.
    void signal_pass(const Call& call, int kind) {
        const auto shape = call.shape("shape");
        const auto cutoff = call.spec["cutoff"].as<std::vector<f64>>();
        const auto width = call.spec["width"].as<std::vector<f64>>();
        const auto filter = [&](const auto& input, const auto& output) {
            if (kind == 0)
                ns::lowpass_3d<"h2h">(input, output, shape, ns::Lowpass{cutoff.at(0), width.at(0)});
            else if (kind == 1)
                ns::highpass_3d<"h2h">(input, output, shape, ns::Highpass{cutoff.at(0), width.at(0)});
            else
                ns::bandpass_3d<"h2h">(input, output, shape,
                                       ns::Bandpass{cutoff.at(0), width.at(0), cutoff.at(1), width.at(1)});
        };
        if (call.spec["inputs"] and call.spec["inputs"].size() > 0) {
            const auto input = call.read<c32>(0, shape.rfft());
            execute_on(call, input, [&](const auto& x) {
                auto output = call.out<c32>(shape.rfft());
                filter(x, output);
                return output;
            });
        } else {
            execute_generate(call, [&] {
                auto output = call.out<f32>(shape.rfft());
                filter(Array<f32, 4>{}, output); // an empty input of the output's type: "no input", as `{}` in noa's tests
                return output;
            });
        }
    }

    void signal_phase_shift(const Call& call) {
        const auto shape = call.shape("shape");
        const auto shift = call.spec["shift"].as<std::vector<f32>>(); // (z,) y, x
        const auto cutoff = f64_or(call, "fftfreq_cutoff", 1);
        const auto input = call.read<c32>(0, shape.rfft());
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<c32>(shape.rfft());
            if (shift.size() == 2)
                ns::phase_shift_2d<"h2h">(x, output, shape, Vec<f32, 2>{shift[0], shift[1]}, cutoff);
            else if (shift.size() == 3)
                ns::phase_shift_3d<"h2h">(x, output, shape, Vec<f32, 3>{shift[0], shift[1], shift[2]}, cutoff);
            else
                throw std::runtime_error("signal.phase_shift: the shift should have two or three values");
            return output;
        });
    }

    void signal_standardize_ifft(const Call& call) {
        const auto shape = call.shape("shape");
        const auto input = call.read<c32>(0, shape.rfft());
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<c32>(shape.rfft());
            ns::standardize_ifft<"h2h">(x, output, shape, {.rank = call.rank(), .norm = call.norm()});
            return output;
        });
    }

    void xform_cubic_bspline_prefilter(const Call& call) {
        const auto input = call.read<f32>(0, call.shape("shape"));
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(x.shape());
            nx::cubic_bspline_prefilter(x, output, {.rank = call.rank()});
            return output;
        });
    }

    [[nodiscard]] auto interp_of(const std::string& name) -> nx::Interp {
        if (name == "nearest") return nx::Interp::NEAREST;
        if (name == "linear") return nx::Interp::LINEAR;
        if (name == "cubic") return nx::Interp::CUBIC;
        if (name == "cubic_bspline") return nx::Interp::CUBIC_BSPLINE;
        if (name == "lanczos4") return nx::Interp::LANCZOS4;
        if (name == "lanczos6") return nx::Interp::LANCZOS6;
        if (name == "lanczos8") return nx::Interp::LANCZOS8;
        if (name == "nearest_fast") return nx::Interp::NEAREST_FAST;
        if (name == "linear_fast") return nx::Interp::LINEAR_FAST;
        if (name == "cubic_bspline_fast") return nx::Interp::CUBIC_BSPLINE_FAST;
        throw std::runtime_error("unknown interp: " + name);
    }

    [[nodiscard]] auto border_of(const std::string& name) -> noa::Border {
        if (name == "zero") return noa::Border::ZERO;
        if (name == "value") return noa::Border::VALUE;
        if (name == "clamp") return noa::Border::CLAMP;
        if (name == "periodic") return noa::Border::PERIODIC;
        if (name == "mirror") return noa::Border::MIRROR;
        if (name == "reflect") return noa::Border::REFLECT;
        throw std::runtime_error("unknown border: " + name);
    }

    // "matrix" is the inverse affine matrix, truncated, row by row in (z, y, x) order: 6 values (2x3) for a
    // 2-D transform, 12 (3x4) for a 3-D one. The input is transformed as it is: for cubic_bspline, prefilter
    // first (xform.cubic_bspline_prefilter), as noa's own tests do.
    void xform_transform(const Call& call) {
        const auto shape = call.shape("shape");
        const auto values = call.spec["matrix"].as<std::vector<f32>>();
        const auto options = nx::TransformOptions<f32>{
            .interp = interp_of(call.spec["interp"] ? call.spec["interp"].as<std::string>() : "linear"),
            .border = border_of(call.spec["border"] ? call.spec["border"].as<std::string>() : "zero"),
            .cvalue = static_cast<f32>(f64_or(call, "cvalue", 0)),
        };
        const auto input = call.read<f32>(0, shape);
        // "texture": true wraps the input in a noa Texture with the interp, border and cvalue of the call
        // (not prefiltered), made once on the device of the input, before the first transform.
        const auto as_texture = call.spec["texture"] and call.spec["texture"].as<bool>();
        const auto texture_options = nx::TextureCTorOptions<f32>{
            .border = options.border, .cvalue = options.cvalue, .prefilter = false,
        };
        std::optional<nx::Texture<2, f32, 4>> texture_2d;
        std::optional<nx::Texture<3, f32, 4>> texture_3d;
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(shape);
            if (as_texture and values.size() == 6) {
                if (not texture_2d)
                    texture_2d.emplace(Array<f32, 4>(x), x.device(), options.interp, texture_options);
                nx::transform_2d(*texture_2d, output, Mat<f32, 2, 3>::from_pointer(values.data()), options);
            } else if (as_texture and values.size() == 12) {
                if (not texture_3d)
                    texture_3d.emplace(Array<f32, 4>(x), x.device(), options.interp, texture_options);
                nx::transform_3d(*texture_3d, output, Mat<f32, 3, 4>::from_pointer(values.data()), options);
            } else if (values.size() == 6)
                nx::transform_2d(x, output, Mat<f32, 2, 3>::from_pointer(values.data()), options);
            else if (values.size() == 12)
                nx::transform_3d(x, output, Mat<f32, 3, 4>::from_pointer(values.data()), options);
            else
                throw std::runtime_error("xform.transform: the matrix should have 6 (2x3) or 12 (3x4) values");
            return output;
        });
    }

    // -- second wave: convolution, correlation, polar grids, spectrum transforms, rotational average ---------

    [[nodiscard]] auto linspace_or(const Call& call, const char* key, const noa::Linspace<f64>& fallback)
        -> noa::Linspace<f64> {
        if (not call.spec[key])
            return fallback;
        const auto v = call.spec[key].as<std::vector<f64>>(); // start, stop, endpoint (0 or 1)
        return noa::Linspace<f64>{v.at(0), v.at(1), v.at(2) != 0};
    }
    [[nodiscard]] auto interp_or(const Call& call, const char* fallback) -> nx::Interp {
        return interp_of(call.spec["interp"] ? call.spec["interp"].as<std::string>() : fallback);
    }

    // inputs: the array (BDHW) and the filter, stored as (1, d, h, w). "rank" is that of the filter.
    void signal_convolve(const Call& call) {
        const auto shape = call.shape("shape");
        const auto fs4 = call.shape("filter_shape");
        const auto options = ns::ConvolveOptions{
            .border = border_of(call.spec["border"] ? call.spec["border"].as<std::string>() : "zero"),
        };
        const auto input = call.read<f32>(0, shape);
        const auto filter = call.read<f32>(1, fs4);
        const auto rank = call.rank();
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(shape);
            if (rank == 1)
                ns::convolve_1d(x, output, filter.reshape(Shape<isize, 1>{fs4[3]}), options);
            else if (rank == 2)
                ns::convolve_2d(x, output, filter.reshape(Shape<isize, 2>{fs4[2], fs4[3]}), options);
            else if (rank == 3)
                ns::convolve_3d(x, output, filter.reshape(Shape<isize, 3>{fs4[1], fs4[2], fs4[3]}), options);
            else
                throw std::runtime_error("signal.convolve: rank should be 1, 2 or 3");
            return output;
        });
    }

    // inputs: the half transforms of lhs and rhs. The map is written centred (h2fc).
    void signal_cross_correlation_map(const Call& call) {
        const auto shape = call.shape("shape");
        const auto name = call.spec["mode"] ? call.spec["mode"].as<std::string>() : std::string("conventional");
        auto mode = ns::Correlation::CONVENTIONAL;
        if (name == "phase") mode = ns::Correlation::PHASE;
        else if (name == "double_phase") mode = ns::Correlation::DOUBLE_PHASE;
        else if (name == "mutual") mode = ns::Correlation::MUTUAL;
        else if (name != "conventional") throw std::runtime_error("unknown correlation mode: " + name);
        const auto options = ns::CrossCorrelationMapOptions{.mode = mode, .rank = call.rank(), .ifft_norm = call.norm()};
        const auto lhs = call.read<c32>(0, shape.rfft());
        const auto rhs = call.read<c32>(1, shape.rfft());
        const auto buffer = noa::empty<c32>(shape.rfft(), call.options); // so that the inputs are left intact
        execute_on(call, lhs, [&](const auto& x) {
            auto output = call.out<f32>(shape);
            ns::cross_correlation_map<"h2fc">(x, rhs, output, options, buffer);
            return output;
        });
    }

    // input: one centred map (fc), rank 2 or 3. Output: (1, 1, 1, rank + 1) = the peak coordinates, then its value.
    template<usize N>
    void signal_cross_correlation_peak(const Call& call) {
        const auto shape = call.shape("shape");
        auto options = ns::CrossCorrelationPeakOptions<N>{};
        if (call.spec["registration_radius"]) {
            const auto v = call.spec["registration_radius"].as<std::vector<i32>>();
            for (usize i{}; i < N; ++i) options.registration_radius[i] = v.at(i);
        }
        if (call.spec["maximum_lag"]) {
            const auto v = call.spec["maximum_lag"].as<std::vector<f64>>();
            for (usize i{}; i < N; ++i) options.maximum_lag[i] = v.at(i);
        }
        auto shape_n = Shape<isize, N>{};
        for (usize i{}; i < N; ++i) shape_n[i] = shape[4 - N + i];
        const auto input = call.read<f32>(0, shape).reshape(shape_n);
        execute_on(call, input, [&](const auto& x) {
            const auto [coordinate, value] = ns::cross_correlation_peak<"fc2fc">(x, options);
            auto output = noa::empty<f32>(Shape4{1, 1, 1, static_cast<isize>(N) + 1});
            const auto span = output.span_1d();
            for (usize i{}; i < N; ++i) span[static_cast<isize>(i)] = static_cast<f32>(coordinate[i]);
            span[static_cast<isize>(N)] = static_cast<f32>(value);
            return output;
        });
    }

    // Square matrices stored one after the other, row by row, under `key`.
    template<typename Matrix>
    [[nodiscard]] auto matrix_of(const Call& call, const char* key, isize index = 0) -> Matrix {
        constexpr usize SIZE = Matrix::ROWS * Matrix::COLS;
        const auto values = call.spec[key].as<std::vector<f32>>();
        if (values.size() < SIZE * static_cast<usize>(index + 1))
            throw std::runtime_error(std::string(key) + ": too few values");
        return Matrix::from_pointer(values.data() + SIZE * static_cast<usize>(index));
    }

    // The same, as an array on the device of the call. With `count`, that many matrices are expected.
    template<typename Matrix>
    [[nodiscard]] auto matrices_of(const Call& call, const char* key, isize count = -1) -> Array<Matrix, 1> {
        constexpr usize SIZE = Matrix::ROWS * Matrix::COLS;
        const auto values = call.spec[key].as<std::vector<f32>>();
        const auto n = static_cast<isize>(values.size() / SIZE);
        if (values.empty() or values.size() % SIZE != 0 or (count >= 0 and n != count))
            throw std::runtime_error(std::string(key) + ": unexpected number of values");
        auto matrices = Array<Matrix, 1>(n);
        for (isize i{}; auto& matrix: matrices.span_1d())
            matrix = Matrix::from_pointer(values.data() + SIZE * static_cast<usize>(i++));
        return matrices.to(call.options);
    }

    // direction 0: cartesian (shape) to polar (polar_shape); 1: polar to cartesian. "center" is (y, x).
    void xform_polar(const Call& call, int direction) {
        const auto shape = call.shape("shape");
        const auto polar_shape = call.shape("polar_shape");
        const auto center = call.spec["center"].as<std::vector<f64>>();
        const auto options = nx::PolarTransformOptions{
            .rho_range = linspace_or(call, "rho_range", noa::Linspace<f64>{0, 0, false}),
            .phi_range = linspace_or(call, "phi_range", noa::Linspace<f64>{0, 0, false}),
            .interp = interp_or(call, "linear"),
        };
        const auto input = call.read<f32>(0, direction == 0 ? shape : polar_shape);
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(direction == 0 ? polar_shape : shape);
            if (direction == 0)
                nx::cartesian2polar(x, output, Vec<f64, 2>{center.at(0), center.at(1)}, options);
            else
                nx::polar2cartesian(x, output, Vec<f64, 2>{center.at(0), center.at(1)}, options);
            return output;
        });
    }

    // input: centred half transforms (hc) of the input slices, logical "shape" (B, 1, H, W); the output is the
    // centred half transforms of the output slices, logical "output_shape" (Bo, 1, Ho, Wo). No weights, no
    // scaling. "input_rotation" is one inverse rotation, or B of them, and "output_rotations" Bo forward rotations,
    // 9 values each, row by row in (z, y, x) order. "windowed_sinc" is the first zero of the insertion sinc
    // (cycle/pix).
    template<typename T>
    void xform_insert_and_extract_central_slices_3d(const Call& call) {
        const auto in4 = call.shape("shape");
        const auto out4 = call.shape("output_shape");
        const auto in3 = Shape3{in4[0], in4[2], in4[3]};
        const auto out3 = Shape3{out4[0], out4[2], out4[3]};
        const auto input_rotations = matrices_of<Mat33<f32>>(call, "input_rotation");
        const auto output_rotations = matrices_of<Mat33<f32>>(call, "output_rotations", out3[0]);
        if (input_rotations.n_elements() != 1 and input_rotations.n_elements() != in3[0])
            throw std::runtime_error("input_rotation should hold one rotation, or one per input slice");
        const auto options = nx::InsertAndExtractCentralSlicesOptions{
            .input_windowed_sinc = {f64_or(call, "windowed_sinc", -1)},
            .fftfreq_cutoff = f64_or(call, "fftfreq_cutoff", 0.5),
        };
        const auto input = call.read<T>(0, in4.rfft());
        const auto launch = [&](const auto& input_rotation) {
            execute_on(call, input, [&](const auto& x) {
                auto output = call.out<T>(out4.rfft());
                nx::insert_and_extract_central_slices_3d<"hc2hc">(
                    x.reshape(in3.rfft()), {}, in3,
                    output.reshape(out3.rfft()), {}, out3,
                    {}, input_rotation,
                    {}, output_rotations,
                    options);
                return output;
            });
        };
        if (input_rotations.n_elements() == 1)
            launch(matrix_of<Mat33<f32>>(call, "input_rotation"));
        else
            launch(input_rotations);
    }

    // The three operations below take complex64 centred half transforms (hc2hc), without weights or scaling.
    // "shape" is the logical shape of the input and "output_shape" that of the output: slices are (N, 1, H, W) and
    // volumes (1, D, H, W). "rotations": N matrices, 9 values each, row by row in (z, y, x) order: inverse rotations
    // for the insertion, forward ones for the rasterisation and the extraction, as in the library.
    // The insertions add to the volume, so it is set to zero first, inside the timed region.
    void xform_insert_central_slices_3d(const Call& call, bool rasterize) {
        const auto in4 = call.shape("shape");
        const auto out4 = call.shape("output_shape");
        const auto slices = Shape3{in4[0], in4[2], in4[3]};
        const auto volume = Shape3{out4[1], out4[2], out4[3]};
        const auto rotations = matrices_of<Mat33<f32>>(call, "rotations", slices[0]);
        const auto cutoff = f64_or(call, "fftfreq_cutoff", 0.5);
        const auto input = call.read<c32>(0, in4.rfft());
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<c32>(out4.rfft());
            noa::fill(output, c32{});
            if (rasterize)
                nx::rasterize_central_slices_3d<"hc2hc">(
                    x.reshape(slices.rfft()), {}, slices, output.reshape(volume.rfft()), {}, volume,
                    {}, rotations, {.fftfreq_cutoff = cutoff});
            else
                nx::insert_central_slices_3d<"hc2hc">(
                    x.reshape(slices.rfft()), {}, slices, output.reshape(volume.rfft()), {}, volume,
                    {}, rotations,
                    {.windowed_sinc = {f64_or(call, "windowed_sinc", -1)}, .fftfreq_cutoff = cutoff});
            return output;
        });
    }

    void xform_extract_central_slices_3d(const Call& call) {
        const auto in4 = call.shape("shape");
        const auto out4 = call.shape("output_shape");
        const auto volume = Shape3{in4[1], in4[2], in4[3]};
        const auto slices = Shape3{out4[0], out4[2], out4[3]};
        const auto rotations = matrices_of<Mat33<f32>>(call, "rotations", slices[0]);
        const auto input = call.read<c32>(0, in4.rfft());
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<c32>(out4.rfft());
            nx::extract_central_slices_3d<"hc2hc">(
                x.reshape(volume.rfft()), {}, volume, output.reshape(slices.rfft()), {}, slices,
                {}, rotations, {.fftfreq_cutoff = f64_or(call, "fftfreq_cutoff", 0.5)});
            return output;
        });
    }

    // Real-space projections of float32 arrays. Images are (N, 1, H, W) and volumes (1, D, H, W). "matrices": one 4x4
    // affine matrix per image, 16 values each, row by row in (z, y, x) order: volume to image for the backward
    // projection, image to volume for the forward one. "window": the size of the projection window.
    void xform_backward_project_3d(const Call& call) {
        const auto in4 = call.shape("shape");
        const auto out4 = call.shape("output_shape");
        const auto matrices = matrices_of<Mat44<f32>>(call, "matrices", in4[0]);
        const auto options = nx::ProjectionOptions{.interp = interp_or(call, "linear")};
        const auto input = call.read<f32>(0, in4);
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(out4);
            nx::backward_project_3d(x.reshape(Shape3{in4[0], in4[2], in4[3]}),
                                    output.reshape(Shape3{out4[1], out4[2], out4[3]}), matrices, options);
            return output;
        });
    }

    void xform_forward_project_3d(const Call& call) {
        const auto in4 = call.shape("shape");
        const auto out4 = call.shape("output_shape");
        const auto matrices = matrices_of<Mat44<f32>>(call, "matrices", out4[0]);
        const auto window = call.spec["window"].as<isize>();
        const auto options = nx::ProjectionOptions{.interp = interp_or(call, "linear")};
        const auto input = call.read<f32>(0, in4);
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(out4);
            nx::forward_project_3d(x.reshape(Shape3{in4[1], in4[2], in4[3]}),
                                   output.reshape(Shape3{out4[0], out4[2], out4[3]}), matrices, window, options);
            return output;
        });
    }

    // input: float32, "shape". "rank" 1, 2 or 3; "window_size"; "border": zero or reflect (the default).
    void signal_median_filter(const Call& call) {
        const auto shape = call.shape("shape");
        const auto rank = call.rank();
        const auto options = ns::MedianFilterOptions{
            .window_size = call.spec["window_size"].as<i32>(),
            .border = border_of(call.spec["border"] ? call.spec["border"].as<std::string>() : "reflect"),
        };
        const auto input = call.read<f32>(0, shape);
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(shape);
            if (rank == 1)
                ns::median_filter_1d(x, output, options);
            else if (rank == 2)
                ns::median_filter_2d(x, output, options);
            else if (rank == 3)
                ns::median_filter_3d(x, output, options);
            else
                throw std::runtime_error("signal.median_filter: rank should be 1, 2 or 3");
            return output;
        });
    }

    // input: a centred half transform (hc); the output is a half transform (h), as in noa's own tests.
    // "matrix" is the inverse rotation, row by row in (z, y, x) order: 4 values (2-D) or 9 (3-D).
    // "shift", optional, is the real-space shift applied after the rotation.
    void xform_transform_spectrum(const Call& call) {
        const auto shape = call.shape("shape");
        const auto values = call.spec["matrix"].as<std::vector<f32>>();
        const auto shift = call.spec["shift"] ? call.spec["shift"].as<std::vector<f32>>() : std::vector<f32>{};
        const auto options = nx::TransformSpectrumOptions{
            .interp = interp_or(call, "linear"),
            .fftfreq_cutoff = f64_or(call, "fftfreq_cutoff", 0.5),
        };
        const auto input = call.read<c32>(0, shape.rfft());
        // "texture": true wraps the input in a noa Texture with the interp of the call and a zero border
        // (not prefiltered), so that the spectrum is read as noa reads a texture.
        if (call.spec["texture"] and call.spec["texture"].as<bool>()) {
            const auto texture_options = nx::TextureCTorOptions<c32>{.border = noa::Border::ZERO, .prefilter = false};
            execute_on(call, input, [&](const auto& x) {
                auto output = call.out<c32>(shape.rfft());
                if (values.size() == 4) {
                    const auto texture = nx::Texture<2, c32, 4>(Array<c32, 4>(x), x.device(), options.interp, texture_options);
                    const auto matrix = Mat<f32, 2, 2>::from_pointer(values.data());
                    nx::transform_spectrum_2d<"hc2h">(texture, output, shape, matrix, noa::Empty{}, options);
                } else if (values.size() == 9) {
                    const auto texture = nx::Texture<3, c32, 4>(Array<c32, 4>(x), x.device(), options.interp, texture_options);
                    const auto matrix = Mat<f32, 3, 3>::from_pointer(values.data());
                    nx::transform_spectrum_3d<"hc2h">(texture, output, shape, matrix, noa::Empty{}, options);
                } else {
                    throw std::runtime_error("xform.transform_spectrum: the matrix should have 4 (2x2) or 9 (3x3) values");
                }
                return output;
            });
            return;
        }
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<c32>(shape.rfft());
            if (values.size() == 4) {
                const auto matrix = Mat<f32, 2, 2>::from_pointer(values.data());
                if (shift.empty())
                    nx::transform_spectrum_2d<"hc2h">(x, output, shape, matrix, noa::Empty{}, options);
                else
                    nx::transform_spectrum_2d<"hc2h">(x, output, shape, matrix, Vec<f32, 2>{shift.at(0), shift.at(1)}, options);
            } else if (values.size() == 9) {
                const auto matrix = Mat<f32, 3, 3>::from_pointer(values.data());
                if (shift.empty())
                    nx::transform_spectrum_3d<"hc2h">(x, output, shape, matrix, noa::Empty{}, options);
                else
                    nx::transform_spectrum_3d<"hc2h">(
                        x, output, shape, matrix, Vec<f32, 3>{shift.at(0), shift.at(1), shift.at(2)}, options);
            } else {
                throw std::runtime_error("xform.transform_spectrum: the matrix should have 4 (2x2) or 9 (3x3) values");
            }
            return output;
        });
    }

    // input: a real half transform (h) of logical "shape"; output: the polar grid (polar_shape), "h2fc".
    void xform_spectrum2polar(const Call& call) {
        const auto shape = call.shape("shape");
        const auto polar_shape = call.shape("polar_shape");
        const auto fallback = nx::PolarTransformSpectrumOptions{};
        const auto options = nx::PolarTransformSpectrumOptions{
            .spectrum_fftfreq = linspace_or(call, "spectrum_fftfreq", fallback.spectrum_fftfreq),
            .rho_range = linspace_or(call, "rho_range", fallback.rho_range),
            .phi_range = linspace_or(call, "phi_range", fallback.phi_range),
            .interp = interp_or(call, "linear"),
        };
        const auto input = call.read<f32>(0, shape.rfft());
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(polar_shape);
            nx::spectrum2polar<"h2fc">(x, shape, output, options);
            return output;
        });
    }

    // input: a real half transform (h) of logical "shape". rank 2: shape (B, 1, H, W), output (B, 1, n_shells);
    // rank 3: shape (1, D, H, W), output (1, n_shells). "quantity": "average" (default) or "weights".
    void xform_rotational_average(const Call& call) {
        const auto shape = call.shape("shape");
        const auto n_shells = call.spec["n_shells"].as<isize>();
        const auto fallback = nx::RotationalAverageOptions{};
        const auto options = nx::RotationalAverageOptions{
            .input_fftfreq = linspace_or(call, "input_fftfreq", fallback.input_fftfreq),
            .output_fftfreq = linspace_or(call, "output_fftfreq", fallback.output_fftfreq),
            .average = not call.spec["average"] or call.spec["average"].as<bool>(),
        };
        const auto want_weights = call.spec["quantity"] and call.spec["quantity"].as<std::string>() == "weights";
        const auto input = call.read<f32>(0, shape.rfft());
        if (call.preallocate) { // both outputs are allocated once; the library zeroes the weights itself
            if (want_weights)
                throw std::runtime_error("xform.rotational_average: no preallocated form for the weights");
            auto weights = noa::empty<f32>(Shape4{shape[0], 1, 1, n_shells}, call.options);
            execute_on(call, input, [&](const auto& x) {
                auto output = call.out<f32>(Shape4{shape[0], 1, 1, n_shells});
                if (call.rank() == 3) {
                    const auto shells = Shape<isize, 2>{shape[0], n_shells};
                    nx::rotational_average<"h2h">(x, shape, output.reshape(shells), weights.reshape(shells), options);
                } else {
                    const auto shells = Shape<isize, 3>{shape[0], 1, n_shells};
                    nx::rotational_average<"h2h">(x, shape, output.reshape(shells), weights.reshape(shells), options);
                }
                return output;
            });
            return;
        }
        if (call.rank() == 3) {
            execute_on(call, input, [&](const auto& x) {
                auto output = noa::empty<f32, 2>({shape[0], n_shells}, call.options);
                // The buffer is zeroed here although the library now zeroes the weights it is given itself.
                auto weights = noa::zeros<f32, 2>({shape[0], n_shells}, call.options);
                nx::rotational_average<"h2h">(x, shape, output, weights, options);
                return want_weights ? weights : output;
            });
        } else {
            execute_on(call, input, [&](const auto& x) {
                auto output = noa::empty<f32, 3>({shape[0], 1, n_shells}, call.options);
                auto weights = noa::zeros<f32, 3>({shape[0], 1, n_shells}, call.options);
                nx::rotational_average<"h2h">(x, shape, output, weights, options);
                return want_weights ? weights : output;
            });
        }
    }

    // -- runtime: median, normalize, extract_subregions --------------------------------------------------------

    // Writes the median of the input (float32, "shape") on one line, with all its digits.
    void runtime_median(const Call& call) {
        const auto input = call.read<f32>(0, call.shape("shape"));
        std::cout << std::setprecision(9) << noa::median(input) << '\n';
    }

    // "mode": min_max, mean_std, l2 or mean_l2. "ddof": 0 or 1. "axes", optional: four 0/1 flags, one per axis
    // of the 4-d shape, 1 for an axis that is reduced; without it the whole array is one set.
    void runtime_normalize(const Call& call) {
        const auto shape = call.shape("shape");
        const auto name = call.spec["mode"].as<std::string>();
        auto options = noa::NormalizeOptions{};
        if (name == "min_max") options.mode = noa::Norm::MIN_MAX;
        else if (name == "mean_std") options.mode = noa::Norm::MEAN_STD;
        else if (name == "l2") options.mode = noa::Norm::L2;
        else if (name == "mean_l2") options.mode = noa::Norm::MEAN_L2;
        else throw std::runtime_error("unknown mode: " + name);
        options.ddof = call.spec["ddof"] ? call.spec["ddof"].as<i32>() : 0;
        const auto input = call.read<f32>(0, shape);
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(shape);
            if (call.spec["axes"]) {
                const auto flags = call.spec["axes"].as<std::vector<i32>>();
                auto axes = noa::ReduceAxes<4>::none();
                for (usize i{}; i < 4; ++i)
                    axes[i] = flags.at(i) != 0;
                noa::normalize(x, output, axes, options);
            } else {
                noa::normalize(x, output, options);
            }
            return output;
        });
    }

    // input: float32, "shape". "origins": four integers per subregion, in (b, d, h, w) order. "subregion_shape":
    // four sizes. "border" and "cvalue" as for the transforms. The output is (n, 1, h, w) for subregions of
    // (1, 1, h, w), or (n, d, h, w) for subregions of (1, d, h, w).
    void runtime_extract_subregions(const Call& call) {
        const auto shape = call.shape("shape");
        const auto sub = call.shape("subregion_shape");
        const auto values = call.spec["origins"].as<std::vector<isize>>();
        const auto count = static_cast<isize>(values.size() / 4);
        auto origins = Array<Vec<isize, 4>, 1>(count);
        for (isize i{}; auto& origin: origins.span_1d()) {
            origin = Vec<isize, 4>{values[4 * i], values[4 * i + 1], values[4 * i + 2], values[4 * i + 3]};
            ++i;
        }
        const auto border = border_of(call.spec["border"] ? call.spec["border"].as<std::string>() : "zero");
        const auto cvalue = static_cast<f32>(f64_or(call, "cvalue", 0));
        const auto device_origins = origins.to(call.options);
        const auto input = call.read<f32>(0, shape);
        execute_on(call, input, [&](const auto& x) {
            auto subregions = noa::empty<f32>(Shape<isize, 5>{count, sub[0], sub[1], sub[2], sub[3]}, call.options);
            noa::extract_subregions(x, subregions, device_origins, border, cvalue);
            return std::move(subregions).reshape(Shape4{count * sub[0], sub[1], sub[2], sub[3]});
        });
    }

    // input: float32, "shape". "quantity": variance (default) or stddev. "ddof": 0 or 1. "axes", optional: four
    // 0/1 flags, 1 for an axis that is reduced; the output then has size 1 on those axes. Without "axes" the
    // whole array is reduced and the double-precision result is printed.
    void runtime_variance(const Call& call) {
        const auto shape = call.shape("shape");
        const auto quantity = call.spec["quantity"] ? call.spec["quantity"].as<std::string>() : std::string("variance");
        if (quantity != "variance" and quantity != "stddev")
            throw std::runtime_error("unknown quantity: " + quantity);
        const bool is_stddev = quantity == "stddev";
        auto options = noa::VarianceOptions{};
        options.ddof = call.spec["ddof"] ? call.spec["ddof"].as<i32>() : 0;
        const auto input = call.read<f32>(0, shape);
        if (not call.spec["axes"]) {
            const f64 result = is_stddev ? noa::stddev(input, options) : noa::variance(input, options);
            std::cout << std::setprecision(17) << result << '\n';
            return;
        }
        const auto flags = call.spec["axes"].as<std::vector<i32>>();
        auto reduced = shape;
        for (usize i{}; i < 4; ++i)
            if (flags.at(i) != 0)
                reduced[i] = 1;
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(reduced);
            if (is_stddev)
                noa::stddev(x, output, options);
            else
                noa::variance(x, output, options);
            return output;
        });
    }

    // input: float32, "shape". Either "border_left" and "border_right", four integers each in (b, d, h, w)
    // order, or "output_shape" for the centred form. "border" and "cvalue" as for the transforms.
    void runtime_resize(const Call& call) {
        const auto shape = call.shape("shape");
        const auto border = border_of(call.spec["border"] ? call.spec["border"].as<std::string>() : "zero");
        const auto cvalue = static_cast<f32>(f64_or(call, "cvalue", 0));
        const auto input = call.read<f32>(0, shape);
        if (call.spec["output_shape"]) {
            const auto output_shape = call.shape("output_shape");
            execute_on(call, input, [&](const auto& x) {
                auto output = call.out<f32>(output_shape);
                noa::resize(x, output, border, cvalue);
                return output;
            });
            return;
        }
        const auto left = call.spec["border_left"].as<std::vector<isize>>();
        const auto right = call.spec["border_right"].as<std::vector<isize>>();
        const auto border_left = Vec<isize, 4>{left.at(0), left.at(1), left.at(2), left.at(3)};
        const auto border_right = Vec<isize, 4>{right.at(0), right.at(1), right.at(2), right.at(3)};
        const auto output_shape = Shape4(shape.vec + border_left + border_right);
        execute_on(call, input, [&](const auto& x) {
            auto output = call.out<f32>(output_shape);
            noa::resize(x, output, border_left, border_right, border, cvalue);
            return output;
        });
    }

    // Writes one integer per line: the fast size of each requested size.
    void fft_next_fast_size(const Call& call) {
        for (const auto size: call.spec["sizes"].as<std::vector<isize>>())
            std::cout << nf::next_fast_size(size) << '\n';
    }

    void run(const Call& call) {
        const auto op = call.spec["op"].as<std::string>();
        if (op == "fft.remap")
            return call.is_complex() ? fft_remap<c32>(call) : fft_remap<f32>(call);
        if (op == "fft.resize")
            return call.is_complex() ? fft_resize<c32>(call) : fft_resize<f32>(call);
        if (op == "fft.r2c") return fft_r2c(call);
        if (op == "fft.c2r") return fft_c2r(call);
        if (op == "fft.c2c") return fft_c2c(call);
        if (op == "fft.next_fast_size") return fft_next_fast_size(call);
        if (op == "runtime.median") return runtime_median(call);
        if (op == "runtime.normalize") return runtime_normalize(call);
        if (op == "runtime.extract_subregions") return runtime_extract_subregions(call);
        if (op == "runtime.variance") return runtime_variance(call);
        if (op == "runtime.resize") return runtime_resize(call);
        if (op == "signal.ctf_isotropic") return signal_ctf_isotropic(call);
        if (op == "signal.ctf_anisotropic") return signal_ctf_anisotropic(call);
        if (op == "signal.lowpass") return signal_pass(call, 0);
        if (op == "signal.highpass") return signal_pass(call, 1);
        if (op == "signal.bandpass") return signal_pass(call, 2);
        if (op == "signal.phase_shift") return signal_phase_shift(call);
        if (op == "signal.standardize_ifft") return signal_standardize_ifft(call);
        if (op == "xform.cubic_bspline_prefilter") return xform_cubic_bspline_prefilter(call);
        if (op == "xform.transform") return xform_transform(call);
        if (op == "signal.convolve") return signal_convolve(call);
        if (op == "signal.cross_correlation_map") return signal_cross_correlation_map(call);
        if (op == "signal.cross_correlation_peak")
            return call.rank() == 3 ? signal_cross_correlation_peak<3>(call) : signal_cross_correlation_peak<2>(call);
        if (op == "xform.cartesian2polar") return xform_polar(call, 0);
        if (op == "xform.polar2cartesian") return xform_polar(call, 1);
        if (op == "xform.transform_spectrum") return xform_transform_spectrum(call);
        if (op == "xform.spectrum2polar") return xform_spectrum2polar(call);
        if (op == "xform.insert_and_extract_central_slices_3d")
            return call.is_complex() ? xform_insert_and_extract_central_slices_3d<c32>(call)
                                     : xform_insert_and_extract_central_slices_3d<f32>(call);
        if (op == "xform.insert_central_slices_3d") return xform_insert_central_slices_3d(call, false);
        if (op == "xform.rasterize_central_slices_3d") return xform_insert_central_slices_3d(call, true);
        if (op == "xform.extract_central_slices_3d") return xform_extract_central_slices_3d(call);
        if (op == "xform.backward_project_3d") return xform_backward_project_3d(call);
        if (op == "xform.forward_project_3d") return xform_forward_project_3d(call);
        if (op == "signal.median_filter") return signal_median_filter(call);
        if (op == "xform.rotational_average") return xform_rotational_average(call);
        throw std::runtime_error("unknown op: " + op);
    }
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "usage: noa_oracle <spec.json>\n";
        return 2;
    }
    try {
        Call call;
        call.spec = YAML::LoadFile(argv[1]);
        if (call.spec["device"])
            call.device = call.spec["device"].as<std::string>();
        if (call.spec["threads"])
            call.threads = call.spec["threads"].as<i32>();
        noa::Session::set_gpu_lazy_loading();
        noa::Session::set_thread_limit(call.threads);
        // "managed" (the default) is unified memory, which the host can read in place. "device" is the default
        // allocator of the device: host memory on a CPU, device memory on a GPU, where files are then read and
        // written through a host copy (untimed, like all file I/O).
        const auto allocator = call.spec["allocator"] ? call.spec["allocator"].as<std::string>() : std::string("managed");
        if (allocator != "managed" and allocator != "device")
            throw std::runtime_error("unknown allocator: " + allocator);
        call.options = ArrayOption(Device(call.device), allocator == "device" ? Allocator::DEFAULT : Allocator::MANAGED);
        // By default the memory pool of a GPU gives its free memory back at every synchronisation, thus after every
        // timed call. "cache_threshold" is the number of bytes that it keeps instead.
        if (call.spec["cache_threshold"])
            call.options.device.set_cache_threshold(call.spec["cache_threshold"].as<usize>());
        const auto output = call.spec["output"] ? call.spec["output"].as<std::string>() : std::string("allocate");
        if (output != "allocate" and output != "preallocate")
            throw std::runtime_error("unknown output: " + output);
        call.preallocate = output == "preallocate";
        run(call);
        if (call.preallocate and not call.used_preallocated)
            throw std::runtime_error("this operation has no form that writes into a preallocated output");
    } catch (const std::exception& e) {
        std::cerr << "noa_oracle: " << e.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "noa_oracle: unknown error\n";
        return 1;
    }
    return 0;
}
