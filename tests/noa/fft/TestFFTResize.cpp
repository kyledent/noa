#include <noa/runtime/Random.hpp>
#include <noa/runtime/Factory.hpp>
#include <noa/runtime/Reduce.hpp>
#include <noa/io/IO.hpp>

#include <noa/fft/core/Layout.hpp>
#include <noa/fft/Resize.hpp>
#include <noa/fft/Remap.hpp>
#include <noa/fft/Transform.hpp>

#include "Assets.hpp"
#include "Catch.hpp"
#include "Utils.hpp"

using namespace ::noa::types;
namespace nf = noa::fft;
namespace fs = std::filesystem;

TEST_CASE("fft::resize()", "[asset]") {
    const fs::path path = test::noa_data_path() / "fft";
    YAML::Node tests = YAML::LoadFile(path / "tests.yaml")["resize"];

    constexpr bool GENERATE_ASSETS = false;
    if constexpr (GENERATE_ASSETS) {
        for (const YAML::Node& node : tests["input"]) {
            const auto shape = node["shape"].as<Shape4>();
            const auto path_input_rfft = path / node["path_h"].as<fs::path>();
            const auto path_input_fft = path / node["path_f"].as<fs::path>();

            const auto input = noa::random(noa::Uniform{-64.f, 64.f}, shape);
            const auto input_rfft = nf::r2c(input);
            noa::write_image(input_rfft, path_input_rfft);

            auto tmp = noa::empty_like<c32>(input);
            nf::remap("h2f", input_rfft, tmp, tmp.shape());
            noa::write_image(tmp, path_input_fft);
        }
    }

    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (auto& device: devices) {
        const auto stream = StreamGuard(device, Stream::SYNC);
        const auto options = ArrayOption(device, Allocator::MANAGED);

        for (size_t i = 0; i < tests["tests"].size(); ++i) {
            const YAML::Node& test = tests["tests"][i];
            const auto filename_input = path / test["input"].as<fs::path>();
            const auto filename_expected = path / test["expected"].as<fs::path>();
            const auto shape_input = test["shape_input"].as<Shape4>();
            const auto shape_expected = test["shape_expected"].as<Shape4>();
            const auto correct_nyquist = test["correct_nyquist"].as<bool>();
            const auto rfft = test["rfft"].as<bool>();
            INFO(i);

            const auto input = noa::read_image<c32>(filename_input, {}, options).data;

            Array<c32, 4> output;
            if (rfft) {
                output = noa::empty<c32>(shape_expected.rfft(), options);
                nf::resize<"h2h">(input, shape_input, output, shape_expected, {.correct_nyquist = correct_nyquist});
            } else {
                output = noa::empty<c32>(shape_expected, options);
                nf::resize<"f2f">(input, shape_input, output, shape_expected, {.correct_nyquist = correct_nyquist});
            }

            if constexpr (GENERATE_ASSETS) {
                noa::io::write_image(output, filename_expected);
            } else {
                const auto expected = noa::read_image<c32>(filename_expected, {}, options).data;
                REQUIRE(test::allclose_abs(expected, output, 1e-10));
            }
        }
    }
}

TEMPLATE_TEST_CASE("fft::resize and remap", "", f32, f64, c32, c64) {
    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    constexpr auto SIZE_RANGE = Pair{32, 64};
    constexpr auto BATCH_RANGE = Pair{1, 4};
    constexpr auto SHAPE_RANGE = test::RandomShapeOptions{.size_range = SIZE_RANGE, .batch_range = BATCH_RANGE};
    const auto shapes = noa::make_tuple(
        Pair{test::random_shape_batched<isize, 1>(1, SHAPE_RANGE), usize{1}},
        Pair{test::random_shape_batched<isize, 2>(1, SHAPE_RANGE), usize{1}},
        Pair{test::random_shape_batched<isize, 2>(2, SHAPE_RANGE), usize{2}},
        Pair{test::random_shape_batched<isize, 3>(1, SHAPE_RANGE), usize{1}},
        Pair{test::random_shape_batched<isize, 3>(2, SHAPE_RANGE), usize{2}},
        Pair{test::random_shape_batched<isize, 3>(3, SHAPE_RANGE), usize{3}},
        Pair{test::random_shape_batched<isize, 4>(3, SHAPE_RANGE), usize{3}},
        Pair{test::random_shape_batched<isize, 5>(3, SHAPE_RANGE), usize{3}},
        Pair{test::random_shape_batched<isize, 6>(3, SHAPE_RANGE), usize{3}}
    );

    shapes.for_each([&]<usize N>(const Pair<Shape<isize, N>, usize>& pair) {
        const auto& [input_shape, rank] = pair;
        auto output_shape = input_shape;

        test::Randomizer<i64> randomizer(0, 20);
        if constexpr (N >= 3)
            if (rank >= 3)
                output_shape[N - 3] += randomizer.get();
        if constexpr (N >= 2)
            if (rank >= 2)
                output_shape[N - 2] += randomizer.get();
        output_shape[N - 1] += randomizer.get();

        INFO(input_shape);
        INFO(output_shape);

        for (auto& device: devices) {
            const auto stream = StreamGuard(device);
            const auto options = ArrayOption(device, Allocator::MANAGED);
            INFO(device);

            Array a0 = noa::random(noa::Uniform<TestType>{-50, 50}, input_shape.rfft(), options);
            Array a1 = nf::resize<"h2h">(a0, input_shape, output_shape, {.rank = rank});
            Array a2 = nf::remap(nf::Layout::H2HC, a1, output_shape, {.rank = rank});
            Array a3 = nf::resize<"hc2hc">(a2, output_shape, input_shape, {.rank = rank});
            Array a4 = nf::remap(nf::Layout::HC2H, a3, input_shape, {.rank = rank});
            REQUIRE(test::allclose_abs_safe(a0, a4, 5e-6));

            a0 = noa::random(noa::Uniform<TestType>{-50, 50}, input_shape, options);
            a1 = nf::resize<"f2f">(a0, input_shape, output_shape, {.rank = rank});
            a2 = nf::remap(nf::Layout::F2FC, a1, output_shape, {.rank = rank});
            a3 = nf::resize<"fc2fc">(a2, output_shape, input_shape, {.rank = rank});
            a4 = nf::remap(nf::Layout::FC2F, a3, input_shape, {.rank = rank});
            REQUIRE(test::allclose_abs_safe(a0, a4, 5e-6));
        }
    });
}

TEST_CASE("fft::resize and remap, compile-time rank") {
    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    const auto shapes = noa::make_tuple(
        test::random_shape_batched<isize, 1>(1),
        test::random_shape_batched<isize, 2>(2),
        test::random_shape_batched<isize, 3>(3),
        test::random_shape_batched<isize, 4>(3),
        test::random_shape_batched<isize, 5>(3),
        test::random_shape_batched<isize, 6>(3)
    );

    shapes.for_each([&]<usize N>(const Shape<isize, N>& input_shape) {
        auto output_shape = input_shape;

        test::Randomizer<i64> randomizer(0, 20);
        if constexpr (N >= 3)
            output_shape[N - 3] += randomizer.get();
        if constexpr (N >= 2)
            output_shape[N - 2] += randomizer.get();
        output_shape[N - 1] += randomizer.get();

        INFO(input_shape);
        INFO(output_shape);

        for (auto& device: devices) {
            const auto stream = StreamGuard(device);
            const auto options = ArrayOption(device, Allocator::MANAGED);
            INFO(device);

            constexpr usize RANK = std::min(N, usize{3});
            Array a0 = noa::random(noa::Uniform{-50., 50.}, input_shape.rfft(), options);
            Array a1 = nf::resize<"h2h", RANK>(a0, input_shape, output_shape);
            Array a2 = nf::remap<RANK>(nf::Layout::H2HC, a1, output_shape);
            Array a3 = nf::resize<"hc2hc", RANK>(a2, output_shape, input_shape);
            Array a4 = nf::remap<RANK>(nf::Layout::HC2H, a3, input_shape);
            REQUIRE(test::allclose_abs_safe(a0, a4, 5e-6));

            a0 = noa::random(noa::Uniform{-50., 50.}, input_shape, options);
            a1 = nf::resize<"f2f", RANK>(a0, input_shape, output_shape);
            a2 = nf::remap<RANK>(nf::Layout::F2FC, a1, output_shape);
            a3 = nf::resize<"fc2fc", RANK>(a2, output_shape, input_shape);
            a4 = nf::remap<RANK>(nf::Layout::FC2F, a3, input_shape);
            REQUIRE(test::allclose_abs_safe(a0, a4, 5e-6));
        }
    });
}

TEST_CASE("fft::resize, correct_nyquist does not depend on the layout") {
    // Cropping a full spectrum to an even size with correct_nyquist must give the same spectrum through the f and
    // fc layouts. The fc path used to "correct" the column at index W/2, which in fc is the zero frequency, and to
    // leave the width-Nyquist column (index 0 in fc) uncorrected.
    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    const auto input_shape = Shape<isize, 3>{2, 64, 62};
    const auto output_shape = Shape<isize, 3>{2, 40, 36};
    for (auto& device: devices) {
        const auto stream = StreamGuard(device);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        INFO(device);

        const Array real = noa::random(noa::Uniform<f32>{-50, 50}, input_shape, options);
        const Array rfft = nf::r2c(real, {.rank = 2});
        const Array full = nf::remap(nf::Layout::H2F, rfft, input_shape, {.rank = 2});
        const Array via_f = nf::resize<"f2f">(
            full, input_shape, output_shape, {.rank = 2, .correct_nyquist = true});

        const Array full_centered = nf::remap(nf::Layout::F2FC, full, input_shape, {.rank = 2});
        const Array via_fc = nf::resize<"fc2fc">(
            full_centered, input_shape, output_shape, {.rank = 2, .correct_nyquist = true});
        const Array via_fc_as_f = nf::remap(nf::Layout::FC2F, via_fc, output_shape, {.rank = 2});

        REQUIRE(test::allclose_abs_safe(via_f, via_fc_as_f, 1e-3));
    }
}

TEST_CASE("fft::resize, correct_nyquist with a run-time rank of 1") {
    // The run-time rank path is compiled for R = 3 and used to apply the Nyquist correction to rank-1 resizes,
    // while resize_1d (compile-time rank) skips it, as documented (rank 2 or 3). Both must agree.
    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    const auto input_shape = Shape<isize, 2>{3, 64};
    const auto output_shape = Shape<isize, 2>{3, 40};
    for (auto& device: devices) {
        const auto stream = StreamGuard(device);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        INFO(device);

        const Array real = noa::random(noa::Uniform<f32>{-50, 50}, input_shape, options);
        const Array rfft = nf::r2c(real, {.rank = 1});
        const Array runtime_rank = nf::resize<"h2h">(rfft, input_shape, output_shape, {.rank = 1, .correct_nyquist = true});
        const Array compile_time_rank = nf::resize_1d<"h2h">(rfft, input_shape, output_shape, {.correct_nyquist = true});
        REQUIRE(test::allclose_abs_safe(runtime_rank, compile_time_rank, 1e-6));
    }
}

TEST_CASE("fft::resize, correct_nyquist averages each Hermitian pair once") {
    // The Nyquist correction averages every element of the new Nyquist plane with its Hermitian partner. On the
    // lines of that plane where the other in-plane axis is zero or Nyquist, both elements of a pair are in the
    // iteration domain, and two threads used to average the same pair at once: on the GPU, cropping 256^3 to 128^3
    // left a few elements on the X=Nyquist plane wrong by up to 0.16 of the peak.
    const auto input_shape = Shape4{1, 256, 256, 256};
    const auto output_shape = Shape4{1, 128, 128, 128};
    const isize Z = output_shape[1], Y = output_shape[2], Wh = output_shape[3] / 2 + 1, nyq_x = output_shape[3] / 2;

    const auto check_plane = [&](const Array<c32, 4>& out) {
        out.eval();
        const auto span = out.span_1d();
        isize n_bad{};
        for (isize z{}; z < Z; ++z) {
            for (isize y{}; y < Y; ++y) {
                const c32 a = span[(z * Y + y) * Wh + nyq_x];
                const c32 b = span[(((Z - z) % Z) * Y + (Y - y) % Y) * Wh + nyq_x];
                if (a.real != b.real or a.imag != -b.imag)
                    ++n_bad;
            }
        }
        return n_bad;
    };

    const auto cpu = Device("cpu");
    const auto reference = [&] {
        auto stream = StreamGuard(cpu, Stream::DEFAULT);
        stream.set_thread_limit(1);
        const auto options = ArrayOption(cpu, Allocator::MANAGED);
        const Array real = noa::random(noa::Uniform<f32>{-1, 1}, input_shape, options);
        const Array rfft = nf::r2c(real, {.rank = 3});
        Array cropped = nf::resize<"h2h">(rfft, input_shape, output_shape, {.rank = 3, .correct_nyquist = true});
        cropped.eval(); // finish on this one-thread stream before it goes out of scope
        return std::pair{rfft, cropped};
    }();
    const auto& [input, expected] = reference;
    REQUIRE(check_plane(expected) == 0);

    std::vector<std::pair<Device, i32>> runs{{cpu, 16}};
    if (Device::is_any_gpu())
        runs.emplace_back(Device("gpu"), 0);
    for (auto& [device, threads]: runs) {
        auto stream = StreamGuard(device, Stream::DEFAULT);
        if (device.is_cpu())
            stream.set_thread_limit(threads);
        INFO(device);
        const Array input_on_device = input.to({.device = device, .allocator = Allocator::MANAGED});
        const Array result = nf::resize<"h2h">(
            input_on_device, input_shape, output_shape, {.rank = 3, .correct_nyquist = true});
        REQUIRE(check_plane(result) == 0);
        REQUIRE(test::allclose_abs_safe(result, expected, 1e-6));
    }
}

TEST_CASE("fft::resize, correct_nyquist with an even width that is not cropped") {
    // Half transforms with an even width store the x-Nyquist column, where both elements of the Hermitian pairs
    // are stored. Cropping only the height or depth to an even size should also correct this column.
    std::vector<Device> devices{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    const auto input_shape = Shape4{2, 10, 12, 14};
    const auto [rank, output_shape] = GENERATE(
        std::pair{usize{2}, Shape4{2, 10, 6, 14}},
        std::pair{usize{2}, Shape4{2, 10, 6, 8}},
        std::pair{usize{3}, Shape4{2, 10, 6, 14}},
        std::pair{usize{3}, Shape4{2, 6, 12, 14}},
        std::pair{usize{3}, Shape4{2, 6, 6, 14}},
        std::pair{usize{3}, Shape4{2, 5, 6, 14}},
        std::pair{usize{3}, Shape4{2, 6, 6, 8}});
    INFO("rank=" << rank << ", output_shape=" << output_shape);

    for (auto& device: devices) {
        const auto stream = StreamGuard(device);
        const auto options = ArrayOption(device, Allocator::MANAGED);
        INFO(device);

        const Array real = noa::random(noa::Uniform<f64>{-50, 50}, input_shape, options);
        const Array rfft = nf::r2c(real, {.rank = rank});
        const auto resize_options = nf::ResizeOptions{.rank = rank, .correct_nyquist = true};
        const Array cropped = nf::resize<"h2h">(rfft, input_shape, output_shape, resize_options);

        // The result should be the transform of a real array.
        const Array round_trip = nf::r2c(nf::c2r(cropped.copy(), output_shape, {.rank = rank}), {.rank = rank});
        CHECK(test::allclose_abs(cropped, round_trip, 1e-8));

        // The columns with both elements of the Hermitian pairs should be the same as with the full transform.
        // The others can differ at the new Y or Z Nyquist: their pair is not in the half transform to be averaged.
        // This is also the case for the X Nyquist if the width is cropped: the full transform has the opposite column.
        const Array full = nf::remap(nf::Layout::H2F, rfft, input_shape, {.rank = rank});
        const Array full_cropped = nf::resize<"f2f">(full, input_shape, output_shape, resize_options);
        const Array expected = nf::remap(nf::Layout::F2H, full_cropped, output_shape, {.rank = rank});
        for (const isize column: {isize{0}, output_shape[3] / 2}) {
            if (column > 0 and input_shape[3] != output_shape[3])
                continue;
            INFO("column=" << column);
            CHECK(test::allclose_abs(
                cropped.subregion(Ellipsis{}, column).copy(), expected.subregion(Ellipsis{}, column).copy(), 1e-8));
        }
    }
}
