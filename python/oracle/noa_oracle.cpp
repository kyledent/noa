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
#include <string>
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
        execute_on(call, input, [&](const auto& x) { return nf::remap(layout, x, shape, {.rank = call.rank()}); });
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
        execute_on(call, input, [&](const auto& x) { return nf::r2c(x, {.rank = call.rank(), .norm = call.norm()}); });
    }

    void fft_c2r(const Call& call) {
        const auto shape = call.shape("shape");
        const auto input = call.read<c32>(0, shape.rfft());
        // A multidimensional c2r destroys its input (FFTW, cuFFT): give every call a fresh copy, untimed.
        execute(
            call,
            [&] { return input.copy(); },
            [&](const auto& x) { return nf::c2r(x, shape, {.rank = call.rank(), .norm = call.norm()}); }
        );
    }

    void fft_c2c(const Call& call) {
        const auto input = call.read<c32>(0, call.shape("shape"));
        const auto sign = call.spec["sign"].as<i32>() < 0 ? nf::Sign::FORWARD : nf::Sign::BACKWARD;
        execute_on(call, input, [&](const auto& x) {
            return nf::c2c(x, sign, {.rank = call.rank(), .norm = call.norm()});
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
                auto output = noa::empty<c32>(shape.rfft(), call.options);
                fill(x, output);
                return output;
            });
        } else {
            execute_generate(call, [&] {
                auto output = noa::empty<f32>(shape.rfft(), call.options);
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
                auto output = noa::empty<c32>(shape.rfft(), call.options);
                filter(x, output);
                return output;
            });
        } else {
            execute_generate(call, [&] {
                auto output = noa::empty<f32>(shape.rfft(), call.options);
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
            auto output = noa::empty<c32>(shape.rfft(), call.options);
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
            auto output = noa::empty<c32>(shape.rfft(), call.options);
            ns::standardize_ifft<"h2h">(x, output, shape, {.rank = call.rank(), .norm = call.norm()});
            return output;
        });
    }

    void xform_cubic_bspline_prefilter(const Call& call) {
        const auto input = call.read<f32>(0, call.shape("shape"));
        execute_on(call, input, [&](const auto& x) {
            auto output = noa::empty<f32>(x.shape(), call.options);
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
        execute_on(call, input, [&](const auto& x) {
            auto output = noa::empty<f32>(shape, call.options);
            if (values.size() == 6)
                nx::transform_2d(x, output, Mat<f32, 2, 3>::from_pointer(values.data()), options);
            else if (values.size() == 12)
                nx::transform_3d(x, output, Mat<f32, 3, 4>::from_pointer(values.data()), options);
            else
                throw std::runtime_error("xform.transform: the matrix should have 6 (2x3) or 12 (3x4) values");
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
        if (op == "signal.ctf_isotropic") return signal_ctf_isotropic(call);
        if (op == "signal.ctf_anisotropic") return signal_ctf_anisotropic(call);
        if (op == "signal.lowpass") return signal_pass(call, 0);
        if (op == "signal.highpass") return signal_pass(call, 1);
        if (op == "signal.bandpass") return signal_pass(call, 2);
        if (op == "signal.phase_shift") return signal_phase_shift(call);
        if (op == "signal.standardize_ifft") return signal_standardize_ifft(call);
        if (op == "xform.cubic_bspline_prefilter") return xform_cubic_bspline_prefilter(call);
        if (op == "xform.transform") return xform_transform(call);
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
        call.options = ArrayOption(Device(call.device), Allocator::MANAGED);
        run(call);
    } catch (const std::exception& e) {
        std::cerr << "noa_oracle: " << e.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "noa_oracle: unknown error\n";
        return 1;
    }
    return 0;
}
