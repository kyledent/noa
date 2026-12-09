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

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include <noa/Session.hpp>
#include <noa/Runtime.hpp>
#include <noa/FFT.hpp>
#include <noa/IO.hpp>

namespace {
    using namespace ::noa::types;
    namespace nf = ::noa::fft;
    namespace fs = std::filesystem;

    struct Call {
        YAML::Node spec;
        ArrayOption options;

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

    template<typename T>
    void fft_remap(const Call& call) {
        const auto layout = nf::Layout::from_string(call.spec["layout"].as<std::string>());
        const auto shape = call.shape("shape");
        const auto input = call.read<T>(0, layout.is_fx2xx() ? shape : shape.rfft());
        const auto output = nf::remap(layout, input, shape, {.rank = call.rank()});
        noa::write_image(output, call.output(0));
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
        Array<T, 4> output;
        // The layout is a template argument in noa.
        if (layout == nf::Layout::H2H)
            output = nf::resize<"h2h">(input, input_shape, output_shape, options);
        else if (layout == nf::Layout::HC2HC)
            output = nf::resize<"hc2hc">(input, input_shape, output_shape, options);
        else if (layout == nf::Layout::F2F)
            output = nf::resize<"f2f">(input, input_shape, output_shape, options);
        else if (layout == nf::Layout::FC2FC)
            output = nf::resize<"fc2fc">(input, input_shape, output_shape, options);
        else
            throw std::runtime_error("fft.resize: the layout should be h, hc, f or fc");
        noa::write_image(output, call.output(0));
    }

    void fft_r2c(const Call& call) {
        const auto input = call.read<f32>(0, call.shape("shape"));
        const auto output = nf::r2c(input, {.rank = call.rank(), .norm = call.norm()});
        noa::write_image(output, call.output(0));
    }

    void fft_c2r(const Call& call) {
        const auto shape = call.shape("shape");
        const auto input = call.read<c32>(0, shape.rfft());
        const auto output = nf::c2r(input, shape, {.rank = call.rank(), .norm = call.norm()});
        noa::write_image(output, call.output(0));
    }

    void fft_c2c(const Call& call) {
        const auto input = call.read<c32>(0, call.shape("shape"));
        const auto sign = call.spec["sign"].as<i32>() < 0 ? nf::Sign::FORWARD : nf::Sign::BACKWARD;
        const auto output = nf::c2c(input, sign, {.rank = call.rank(), .norm = call.norm()});
        noa::write_image(output, call.output(0));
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
        const auto device = call.spec["device"] ? call.spec["device"].as<std::string>() : std::string("cpu");
        noa::Session::set_gpu_lazy_loading();
        noa::Session::set_thread_limit(call.spec["threads"] ? call.spec["threads"].as<i32>() : 1);
        call.options = ArrayOption(Device(device), Allocator::MANAGED);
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
