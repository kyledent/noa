#include <noa/xform/core/Transform.hpp>
#include <noa/xform/core/Euler.hpp>
#include <noa/xform/FourierProject.hpp>

#include <noa/Runtime.hpp>
#include <noa/IO.hpp>
#include <noa/Signal.hpp>
#include <noa/FFT.hpp>

#include "Assets.hpp"
#include "Catch.hpp"
#include "Utils.hpp"

using namespace ::noa::types;
namespace nx = noa::xform;
using Interp = nx::Interp;

TEST_CASE("xform::rasterize_central_slices_3d", "[asset]") {
    const Path path = test::noa_data_path() / "xform";
    const YAML::Node tests = YAML::LoadFile(path / "tests.yaml")["rasterize_central_slices_3d"];
    constexpr bool COMPUTE_ASSETS = false;

    auto devices = std::vector<Device>{"cpu"};
    if (not COMPUTE_ASSETS and Device::is_any_gpu())
        devices.emplace_back("gpu");

    for (size_t nb{}; nb < tests["tests"].size(); ++nb) {
        INFO("test number = " << nb);

        const YAML::Node& parameters = tests["tests"][nb];
        const auto slice_shape = test::shape3_from_yaml(parameters["slice_shape"], true);
        const auto volume_shape = test::shape3_from_yaml(parameters["volume_shape"], false);
        const auto target_shape = test::shape3_from_yaml(parameters["target_shape"], false);
        const auto scale = Vec<f32, 2>::from_value(parameters["scale"].as<f32>());
        const auto rotate = parameters["rotate"].as<std::vector<f32>>();
        const auto fftfreq_cutoff = parameters["fftfreq_cutoff"].as<f64>();
        const auto ews_radius = Vec<f64, 2>::from_value(parameters["ews_radius"].as<f64>());
        const auto volume_filename = path / parameters["volume_filename"].as<Path>();

        const auto inv_scaling_matrix = nx::scale(1 / scale);
        auto fwd_rotation_matrices = noa::empty<Mat33<f32>>(std::ssize(rotate));
        for (size_t i{}; auto& fwd_rotation_matrix: fwd_rotation_matrices.span())
            fwd_rotation_matrix = nx::euler2matrix(
                noa::deg2rad(Vec{0.f, rotate[i++], 0.f}), {.axes="zyx"});

        for (auto& device: devices) {
            const auto stream = StreamGuard(device);
            const auto options = ArrayOption{.device = device, .allocator = Allocator::MANAGED};
            INFO(device);

            if (fwd_rotation_matrices.device() != device)
                fwd_rotation_matrices = fwd_rotation_matrices.to({device});

            // Backward project.
            const Array slice_fft = noa::linspace(slice_shape.rfft(), noa::Linspace<f32>{1, 10, true}, options);
            const Array volume_fft = noa::zeros<f32>(volume_shape.rfft(), options);
            nx::rasterize_central_slices_3d<"HC2HC">(
                slice_fft, {}, slice_shape, volume_fft, {}, volume_shape,
                inv_scaling_matrix, fwd_rotation_matrices, nx::RasterizeCentralSlicesWithEWSOptions{
                    .fftfreq_cutoff = fftfreq_cutoff,
                    .target_shape = target_shape,
                    .ews_radius = ews_radius,
                });

            if constexpr (COMPUTE_ASSETS) {
                noa::write_image(volume_fft, volume_filename);
            } else {
                const Array asset_volume_fft = noa::read_image<f32, 3>(volume_filename).data;
                REQUIRE(test::allclose_abs_safe(asset_volume_fft, volume_fft, 1e-5));
            }
        }
    }
}

TEMPLATE_TEST_CASE("xform::rasterize_central_slices_3d, remap", "", f32, c32) {
    auto devices = std::vector<Device>{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    constexpr auto slice_shape = Shape3{20, 64, 64};
    constexpr auto grid_shape = Shape3{128, 128, 128};

    auto fwd_rotation_matrices = Array<Mat33<f32>, 1>(slice_shape[0]);
    for (size_t i{}; auto& matrix: fwd_rotation_matrices.span())
        matrix = nx::euler2matrix(
            noa::deg2rad(Vec<f32, 3>::from_values(0, i++ * 2, 0)), {.axes="zyx"});

    for (auto& device: devices) {
        const auto stream = StreamGuard(device);
        const auto options = ArrayOption{device, Allocator::MANAGED};
        INFO(device);

        if (fwd_rotation_matrices.device() != device)
            fwd_rotation_matrices = fwd_rotation_matrices.to({.device = device});

        const Array slice_fft = noa::linspace(slice_shape.rfft(), noa::Linspace{TestType{1}, TestType{10}, true}, options);
        const Array grid_fft0 = noa::zeros<TestType>(grid_shape.rfft(), options);
        const Array grid_fft1 = grid_fft0.copy();
        const Array grid_fft2 = grid_fft0.copy();

        // With centered slices.
        nx::rasterize_central_slices_3d<"hc2hc">(
            slice_fft, {}, slice_shape, grid_fft0, {}, grid_shape,
            {}, fwd_rotation_matrices, {.fftfreq_cutoff = 0.45});
        nx::rasterize_central_slices_3d<"HC2H">(
            slice_fft, {}, slice_shape, grid_fft1, {}, grid_shape,
            {}, fwd_rotation_matrices, {.fftfreq_cutoff = 0.45});
        noa::fft::remap_3d("h2hc", grid_fft1, grid_fft2, grid_shape);
        REQUIRE(test::allclose_abs_safe(grid_fft0, grid_fft2, 5e-5));

        // With non-centered slices.
        noa::fill(grid_fft0, TestType{});
        noa::fill(grid_fft1, TestType{});
        nx::rasterize_central_slices_3d<"h2hc">(
            slice_fft, {}, slice_shape, grid_fft0, {}, grid_shape,
            {}, fwd_rotation_matrices, {.fftfreq_cutoff = 0.45});
        nx::rasterize_central_slices_3d<"h2h">(
            slice_fft, {}, slice_shape, grid_fft1, {}, grid_shape,
            {}, fwd_rotation_matrices, {.fftfreq_cutoff = 0.45});
        noa::fft::remap_3d("h2hc", grid_fft1, grid_fft2, grid_shape);
        REQUIRE(test::allclose_abs_safe(grid_fft0, grid_fft2, 5e-5));
    }
}

TEMPLATE_TEST_CASE("xform::rasterize_central_slices_3d, weights", "", f32, f64) {
    auto devices = std::vector<Device>{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    constexpr auto slice_shape = Shape3{20, 64, 64};
    constexpr auto grid_shape = Shape3{64, 64, 64};

    auto fwd_rotation_matrices = noa::empty<Mat33<f64>>(slice_shape[0]);
    for (i64 i{}; auto& fwd_rotation_matrix: fwd_rotation_matrices.span())
        fwd_rotation_matrix = nx::euler2matrix(
            noa::deg2rad(Vec<f64, 3>::from_values(0, i * 2, 0)), {.axes="zyx"});

    for (auto& device: devices) {
        const auto stream = StreamGuard(device);
        const auto options = ArrayOption{.device = device, .allocator = Allocator::MANAGED};
        INFO(device);

        if (fwd_rotation_matrices.device() != device)
            fwd_rotation_matrices = fwd_rotation_matrices.to({device});

        const Array slice_fft = noa::random(noa::Uniform<TestType>{-10, 10}, slice_shape.rfft(), options);
        const Array grid_fft0 = noa::zeros<TestType>(grid_shape.rfft(), options);
        const Array grid_fft1 = grid_fft0.copy();

        nx::rasterize_central_slices_3d<"hc2hc">(
            slice_fft, slice_fft.copy(), slice_shape, grid_fft0, grid_fft1, grid_shape,
            {}, fwd_rotation_matrices, {.fftfreq_cutoff = 0.45});
        REQUIRE(test::allclose_abs_safe(grid_fft0, grid_fft1, 5e-5));
    }
}

TEST_CASE("xform::rasterize_central_slices_3d, stays within the stored columns") {
    // A contribution at x > W/2 used to land in the first column of the next row (or past the buffer on the
    // last row). Spread the slice's last column to x = 3*9/7 = 3.86 with a wider target shape: the part at
    // x = 4 is outside the stored 7/2+1 = 4 columns and must be dropped, leaving the x = 0 plane untouched.
    constexpr auto slice_shape = Shape3{1, 7, 7};
    constexpr auto volume_shape = Shape3{7, 7, 7};
    const auto slice = noa::zeros<f32>(slice_shape.rfft());
    const auto slice_span = slice.span();
    for (isize y{}; y < slice_shape[1]; ++y)
        slice_span(0, y, 3) = 1;
    const auto volume = noa::zeros<f32>(volume_shape.rfft());
    nx::rasterize_central_slices_3d<"h2h">(
        slice, {}, slice_shape, volume, {}, volume_shape,
        {}, Mat33<f32>::eye(1), {.fftfreq_cutoff = 1, .target_shape = Shape3{7, 7, 9}});

    const auto volume_span = volume.span();
    f64 x0_plane{}, total{};
    for (isize z{}; z < volume_shape[0]; ++z) {
        for (isize y{}; y < volume_shape[1]; ++y) {
            x0_plane += std::abs(volume_span(z, y, 0));
            for (isize x{}; x < volume_shape[2] / 2 + 1; ++x)
                total += std::abs(volume_span(z, y, x));
        }
    }
    REQUIRE(total > 0);
    REQUIRE(x0_plane == 0);
}

TEST_CASE("xform::rasterize_central_slices_3d, complex slices are conjugated across x = 0") {
    // A slice element that the rotation sends to x < 0 is inserted at the opposite frequency, as its conjugate.
    auto devices = std::vector<Device>{"cpu"};
    if (Device::is_any_gpu())
        devices.emplace_back("gpu");

    constexpr auto slice_shape = Shape3{1, 32, 32};
    constexpr auto volume_shape = Shape3{32, 32, 32};

    for (auto& device: devices) {
        const auto stream = StreamGuard(device);
        const auto options = ArrayOption{device, Allocator::MANAGED};
        INFO(device);

        const Array real = noa::random(noa::Uniform<f32>{1, 10}, slice_shape.rfft(), options);
        const Array imag = noa::random(noa::Uniform<f32>{1, 10}, slice_shape.rfft(), options);
        const Array slice = noa::empty<c32>(slice_shape.rfft(), options);
        const Array slice_conj = noa::empty<c32>(slice_shape.rfft(), options);
        real.eval();
        imag.eval();
        for (isize y{}; y < slice_shape[1]; ++y) {
            for (isize x{}; x < slice_shape[2] / 2 + 1; ++x) {
                const auto re = real.span()(0, y, x);
                const auto im = imag.span()(0, y, x);
                slice.span()(0, y, x) = c32{re, im};
                slice_conj.span()(0, y, x) = c32{re, -im};
            }
        }

        const auto rasterize = [&](const auto& input, const Mat33<f32>& rotation) {
            using value_t = noa::traits::mutable_value_type_t<decltype(input)>;
            const Array volume = noa::zeros<value_t>(volume_shape.rfft(), options);
            nx::rasterize_central_slices_3d<"h2h">(
                input, {}, slice_shape, volume, {}, volume_shape,
                {}, rotation, {.fftfreq_cutoff = 0.45});
            return volume;
        };

        // Half a turn around z sends (y, x) to (-y, -x), so every element with x > 0 crosses.
        const auto identity = Mat33<f32>::eye(1);
        const auto half_turn = Mat33<f32>::from_diagonal(Vec<f32, 3>{1, -1, -1});
        REQUIRE(test::allclose_abs_safe(rasterize(slice, half_turn), rasterize(slice_conj, identity), 1e-5));

        // Conjugating leaves the real part alone, so it should match the real slice for any rotation.
        for (const f32 angle: {25.f, 100.f, 160.f, 250.f}) {
            INFO("angle = " << angle);
            const auto rotation = nx::euler2matrix(noa::deg2rad(Vec{angle, 20.f, 10.f}), {.axes = "zyx"});
            const Array volume = rasterize(slice, rotation).eval();
            const Array expected = rasterize(real, rotation).eval();
            f64 max_error{};
            for (isize z{}; z < volume_shape[0]; ++z)
                for (isize y{}; y < volume_shape[1]; ++y)
                    for (isize x{}; x < volume_shape[2] / 2 + 1; ++x)
                        max_error = std::max(max_error, static_cast<f64>(std::abs(
                            volume.span()(z, y, x).real - expected.span()(z, y, x))));
            REQUIRE(max_error < 1e-4);
        }
    }
}
