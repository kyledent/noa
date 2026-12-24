#include <noa/runtime/Factory.hpp>
#include <noa/runtime/Random.hpp>
#include <noa/runtime/Ewise.hpp>

#include <noa/io/IO.hpp>
#include <noa/fft/Remap.hpp>
#include <noa/signal/Bandpass.hpp>

#include "Assets.hpp"
#include "Catch.hpp"
#include "Utils.hpp"

using namespace noa::types;

TEST_CASE("signal::lowpass()", "[asset]") {
    constexpr bool COMPUTE_ASSETS = false;
    const Path path_base = test::noa_data_path() / "signal";
    YAML::Node tests = YAML::LoadFile(path_base / "tests.yaml")["lowpass"];

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (size_t nb = 0; nb < tests.size(); ++nb) {
        INFO("test number = " << nb);

        const YAML::Node& test = tests[nb];
        const auto shape = test["shape"].as<Shape4>();
        const auto cutoff = test["cutoff"].as<f64>();
        const auto width = test["width"].as<f64>();
        const auto filename_expected = path_base / test["path"].as<Path>();

        if (COMPUTE_ASSETS) {
            auto no_batch_shape = shape;
            no_batch_shape[0] = 1;
            const auto filter_expected = noa::empty<f32>(no_batch_shape.rfft());
            noa::signal::lowpass_3d<"h2h">({}, filter_expected, no_batch_shape, {cutoff, width});
            noa::write_image(filter_expected, filename_expected);
            continue;
        }

        // Get expected filter. Asset is not batched so broadcast batch dimension.
        auto filter_expected = noa::broadcast(noa::read_image<f32>(filename_expected).data, shape.rfft());

        for (auto& device: devices) {
            const auto stream = StreamGuard(device, Stream::DEFAULT);
            const auto options = ArrayOption(device, Allocator::MANAGED);
            INFO(device);

            if (device != filter_expected.device())
                filter_expected = filter_expected.to(options);

            // Test saving the mask.
            const Array filter_result = noa::empty<f32>(shape.rfft(), options);
            noa::signal::lowpass_3d<"h2h">({}, filter_result, shape, {cutoff, width});
            REQUIRE(test::allclose_abs(filter_expected, filter_result, 1e-6));

            // Test on-the-fly, in-place.
            const Array input = noa::random(noa::Uniform<f32>{-5, 5}, shape.rfft(), options);
            const Array expected = noa::empty_like(input);
            noa::ewise(noa::wrap(input, filter_expected), expected, noa::Multiply{});

            const Array result = input.copy();
            noa::signal::lowpass_3d<"h2h">(result, result, shape, {cutoff, width});

            REQUIRE(test::allclose_abs(expected, result, 1e-6));
        }
    }
}

TEMPLATE_TEST_CASE("signal::lowpass(), remap", "", f16, f32, f64) {
    const auto shape = test::random_shape_batched<isize, 3>(2);
    constexpr f64 cutoff = 0.4;
    constexpr f64 width = 0.1;

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (auto& device: devices) {
        const auto stream = StreamGuard(device, Stream::DEFAULT);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        INFO(device);

        const auto filter_expected = noa::empty<TestType>(shape.rfft(), options);
        const auto filter_result = noa::empty_like(filter_expected);
        const auto filter_remapped = noa::empty_like(filter_expected);

        // H2HC
        noa::signal::lowpass_2d<"h2h">({}, filter_expected, shape, {cutoff, width});
        noa::signal::lowpass_2d<"h2hc">({}, filter_result, shape, {cutoff, width});
        noa::fft::remap_2d("hc2h", filter_result, filter_remapped, shape);
        REQUIRE(test::allclose_abs(filter_expected, filter_remapped, 1e-6));

        // HC2HC
        noa::signal::lowpass_2d<"h2h">({}, filter_expected, shape, {cutoff, width});
        noa::signal::lowpass_2d<"hc2hc">({}, filter_result, shape, {cutoff, width});
        noa::fft::remap_2d("hc2h", filter_result, filter_remapped, shape);
        REQUIRE(test::allclose_abs(filter_expected, filter_remapped, 1e-6));

        // HC2H
        noa::signal::lowpass_2d<"h2h">({}, filter_expected, shape, {cutoff, width});
        noa::signal::lowpass_2d<"hc2h">({}, filter_result, shape, {cutoff, width});
        REQUIRE(test::allclose_abs(filter_expected, filter_result, 1e-6));
    }
}

TEST_CASE("signal::highpass()", "[asset]") {
    constexpr bool COMPUTE_ASSETS = false;
    const Path path_base = test::noa_data_path() / "signal";
    YAML::Node tests = YAML::LoadFile(path_base / "tests.yaml")["highpass"];

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (size_t nb = 0; nb < tests.size(); ++nb) {
        INFO("test number = " << nb);

        const YAML::Node& test = tests[nb];
        const auto shape = test["shape"].as<Shape4>();
        const auto cutoff = test["cutoff"].as<f64>();
        const auto width = test["width"].as<f64>();
        const auto filename_expected = path_base / test["path"].as<Path>();

        if (COMPUTE_ASSETS) {
            auto no_batch_shape = shape;
            no_batch_shape[0] = 1;
            const auto filter_expected = noa::empty<f32>(no_batch_shape.rfft());
            noa::signal::highpass_3d<"h2h">({}, filter_expected, no_batch_shape, {cutoff, width});
            noa::write_image(filter_expected, filename_expected);
            continue;
        }

        // Get expected filter. Asset is not batched so copy to all batches.
        auto filter_expected = noa::broadcast(noa::read_image<f32>(filename_expected).data, shape.rfft());

        for (auto& device: devices) {
            const auto stream = StreamGuard(device, Stream::DEFAULT);
            const auto options = ArrayOption(device, Allocator::MANAGED);
            INFO(device);

            if (device != filter_expected.device())
                filter_expected = filter_expected.to(options);

            // Test saving the mask.
            const auto filter_result = noa::empty<f32>(shape.rfft(), options);
            noa::signal::highpass_3d<"h2h">({}, filter_result, shape, {cutoff, width});
            REQUIRE(test::allclose_abs(filter_expected, filter_result, 1e-6));

            // Test on-the-fly, in-place.
            const auto input = noa::random(noa::Uniform<f32>{-5, 5}, shape.rfft(), options);
            const auto expected = noa::empty_like(input);
            noa::ewise(noa::wrap(input, filter_expected), expected, noa::Multiply{});

            const auto result = input.copy();
            noa::signal::highpass_3d<"h2h">(result, result, shape, {cutoff, width});

            REQUIRE(test::allclose_abs(expected, result, 1e-6));
        }
    }
}

TEMPLATE_TEST_CASE("signal::highpass(), remap", "", f16, f32, f64) {
    const auto shape = test::random_shape_batched<isize, 6>(1);
    constexpr f64 cutoff = 0.4;
    constexpr f64 width = 0.1;

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (auto& device: devices) {
        const auto stream = StreamGuard(device, Stream::DEFAULT);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        INFO(device);

        const auto filter_expected = noa::empty<TestType>(shape.rfft(), options);
        const auto filter_result = noa::empty_like(filter_expected);
        const auto filter_remapped = noa::empty_like(filter_expected);

        // H2HC
        noa::signal::highpass_1d<"H2H">({}, filter_expected, shape, {cutoff, width});
        noa::signal::highpass_1d<"H2HC">({}, filter_result, shape, {cutoff, width});
        noa::fft::remap_1d("HC2H", filter_result, filter_remapped, shape);
        REQUIRE(test::allclose_abs(filter_expected, filter_remapped, 1e-6));

        // HC2HC
        noa::signal::highpass_1d<"H2H">({}, filter_expected, shape, {cutoff, width});
        noa::signal::highpass_1d<"HC2HC">({}, filter_result, shape, {cutoff, width});
        noa::fft::remap_1d("HC2H", filter_result, filter_remapped, shape);
        REQUIRE(test::allclose_abs(filter_expected, filter_remapped, 1e-6));

        // HC2H
        noa::signal::highpass_1d<"H2H">({}, filter_expected, shape, {cutoff, width});
        noa::signal::highpass_1d<"HC2H">({}, filter_result, shape, {cutoff, width});
        REQUIRE(test::allclose_abs(filter_expected, filter_result, 1e-6));
    }
}

TEST_CASE("signal::bandpass()", "[asset]") {
    constexpr bool COMPUTE_ASSETS = false;
    const Path path_base = test::noa_data_path() / "signal";
    YAML::Node tests = YAML::LoadFile(path_base / "tests.yaml")["bandpass"];

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (size_t nb = 0; nb < tests.size(); ++nb) {
        INFO("test number = " << nb);

        const YAML::Node& test = tests[nb];
        const auto shape = test["shape"].as<Shape4>();
        const auto cutoff = test["cutoff"].as<std::vector<f64>>();
        const auto width = test["width"].as<std::vector<f64>>();
        const auto bandpass_options = noa::signal::Bandpass{cutoff[0], width[0], cutoff[1], width[1]};
        const auto filename_expected = path_base / test["path"].as<Path>();

        if (COMPUTE_ASSETS) {
            auto no_batch_shape = shape;
            no_batch_shape[0] = 1;
            const auto filter_expected = noa::empty<f32>(no_batch_shape.rfft());
            noa::signal::bandpass_3d<"h2h">({}, filter_expected, no_batch_shape, bandpass_options);
            noa::write_image(filter_expected, filename_expected);
            continue;
        }

        // Get expected filter. Asset is not batched so copy to all batches.
        auto filter_expected = noa::broadcast(noa::read_image<f32>(filename_expected).data, shape.rfft());

        for (auto& device: devices) {
            const auto stream = StreamGuard(device, Stream::DEFAULT);
            const auto options = ArrayOption(device, Allocator::MANAGED);
            INFO(device);

            if (device != filter_expected.device())
                filter_expected = filter_expected.to(options);

            // Test saving the mask.
            const auto filter_result = noa::empty<f32>(shape.rfft(), options);
            noa::signal::bandpass_3d<"h2h">({}, filter_result, shape, bandpass_options);
            REQUIRE(test::allclose_abs(filter_expected, filter_result, 1e-6));

            // Test on-the-fly, in-place.
            const auto input = noa::random(noa::Uniform<f32>{-5, 5}, shape.rfft(), options);
            const auto expected = noa::empty_like(input);
            noa::ewise(noa::wrap(input, filter_expected), expected, noa::Multiply{});

            const auto result = input.copy();
            noa::signal::bandpass_3d<"h2h">(result, result, shape, bandpass_options);

            REQUIRE(test::allclose_abs(expected, result, 1e-6));
        }
    }
}

TEMPLATE_TEST_CASE("signal::bandpass(), remap", "", f16, f32, f64) {
    const auto shape = test::random_shape_batched<isize, 3>(3);
    constexpr auto bandpass = noa::signal::Bandpass{
        .highpass_cutoff = 0.1,
        .highpass_width = 0.1,
        .lowpass_cutoff = 0.4,
        .lowpass_width = 0.1,
    };

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (auto& device: devices) {
        const auto stream = StreamGuard(device, Stream::DEFAULT);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        INFO(device);

        const auto filter_expected = noa::empty<TestType>(shape.rfft(), options);
        const auto filter_result = noa::empty_like(filter_expected);
        const auto filter_remapped = noa::empty_like(filter_expected);

        // H2HC
        noa::signal::bandpass_3d<"H2H">({}, filter_expected, shape, bandpass);
        noa::signal::bandpass_3d<"H2HC">({}, filter_result, shape, bandpass);
        noa::fft::remap_3d("HC2H", filter_result, filter_remapped, shape);
        REQUIRE(test::allclose_abs(filter_expected, filter_remapped, 1e-6));

        // HC2HC
        noa::signal::bandpass_3d<"H2H">({}, filter_expected, shape, bandpass);
        noa::signal::bandpass_3d<"HC2HC">({}, filter_result, shape, bandpass);
        noa::fft::remap_3d("HC2H", filter_result, filter_remapped, shape);
        REQUIRE(test::allclose_abs(filter_expected, filter_remapped, 1e-6));

        // HC2H
        noa::signal::bandpass_3d<"H2H">({}, filter_expected, shape, bandpass);
        noa::signal::bandpass_3d<"HC2H">({}, filter_result, shape, bandpass);
        REQUIRE(test::allclose_abs(filter_expected, filter_result, 1e-6));
    }
}

TEMPLATE_TEST_CASE("signal::bandpass(), cpu vs gpu", "", f32, f64) {
    if (not Device::is_any_gpu())
        return;

    const auto shape = test::random_shape_batched<isize, 4>(3);
    constexpr f64 cutoff = 0.4;
    constexpr f64 width = 0.1;

    const auto cpu_output = noa::empty<TestType>(shape.rfft());
    const auto gpu_output = noa::empty<TestType>(shape.rfft(), {.device = "gpu", .allocator = "pitched"});

    noa::signal::lowpass_3d<"h2h">({}, cpu_output, shape, {cutoff, width});
    noa::signal::lowpass_3d<"h2h">({}, gpu_output, shape, {cutoff, width});
    REQUIRE(test::allclose_abs(cpu_output, gpu_output.to_cpu(), 5e-6));

    noa::signal::highpass_1d<"h2h">({}, cpu_output, shape, {cutoff, width});
    noa::signal::highpass_1d<"h2h">({}, gpu_output, shape, {cutoff, width});
    REQUIRE(test::allclose_abs(cpu_output, gpu_output.to_cpu(), 5e-6));

    noa::signal::bandpass_2d<"h2h">({}, cpu_output, shape, {0.1, 0.1, 0.45, 0.05});
    noa::signal::bandpass_2d<"h2h">({}, gpu_output, shape, {0.1, 0.1, 0.45, 0.05});
    REQUIRE(test::allclose_abs(cpu_output, gpu_output.to_cpu(), 5e-6));
}

namespace {
    struct LinearFilter {
        constexpr auto operator()(const Vec<f32, 2>& fftfreq) const -> f32 { return 2 * fftfreq[0] + fftfreq[1]; }
    };
}

TEST_CASE("signal::filter_spectrum(), number of cpu threads") {
    // The number of threads depends on the size, so go from one to several threads.
    // Each thread has its own copy of the filter, which should get the same frequencies.
    auto stream = StreamGuard(Device{}, Stream::DEFAULT);

    for (isize size: {63, 127, 181, 256, 384, 512}) {
        const auto shape = Shape<isize, 3>{2, size, size};
        const auto input = noa::random<c32, 3>(noa::Uniform<f32>{-1, 2}, shape.rfft());

        const auto run = [&](const auto& output_lowpass, const auto& output_filter) {
            noa::signal::lowpass_2d<"h2hc">(input, output_lowpass, shape, {0.3, 0.1});
            noa::signal::filter_spectrum_2d<"h2h">(input, output_filter, shape, LinearFilter{});
        };

        stream.set_thread_limit(1);
        const auto expected_lowpass = noa::empty_like(input);
        const auto expected_filter = noa::empty_like(input);
        run(expected_lowpass, expected_filter);

        for (i32 n_threads: {2, 5, 8}) {
            INFO("shape=" << shape << ", n_threads=" << n_threads);
            stream.set_thread_limit(n_threads);
            const auto result_lowpass = noa::empty_like(input);
            const auto result_filter = noa::empty_like(input);
            run(result_lowpass, result_filter);
            REQUIRE(test::allclose_abs(expected_lowpass, result_lowpass, 0.f));
            REQUIRE(test::allclose_abs(expected_filter, result_filter, 0.f));
        }
    }
}
