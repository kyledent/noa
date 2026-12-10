#include <noa/Xform.hpp>
#include <noa/Runtime.hpp>
#include <noa/FFT.hpp>
#include <noa/Signal.hpp>
#include <noa/IO.hpp>

#include "Catch.hpp"

TEST_CASE("xform:: correct Fourier interpolation", "[.]") {
    using namespace noa::types;
    namespace nx = noa::xform;
    namespace nf = noa::fft;
    namespace ns = noa::signal;

    auto input = noa::random<f64, 2>(noa::Uniform(1.4, 1.5), Shape2{512, 512});
    nx::draw_2d(input, input, nx::Rectangle{.center = Vec{256., 256.,}, .radius = Vec{100., 100.}, .smoothness = 20.}.get());
    noa::write_image(input, "~/tmp/noa/input.mrc");

    const auto interp = nx::Interp::LANCZOS4;
    // nx::fourier_interpolation_correction_2d(input, input, {.interp = interp});

    auto input_rfft = nf::rfft2(input);
    auto output_rfft = noa::empty_like(input_rfft);
    auto center = (input.shape().vec / 2).as<f64>();
    ns::phase_shift_2d<"h">(input_rfft, input_rfft, input.shape(), -center);
    nx::transform_spectrum_2d<"h">(
        input_rfft, output_rfft, input.shape(), nx::rotate(noa::deg2rad(45.)), {}, {.interp = interp});
    ns::phase_shift_2d<"h">(output_rfft, output_rfft, input.shape(), center);
    auto output = nf::irfft2(output_rfft, input.shape());
    noa::write_image(output, "~/tmp/noa/output_4.mrc");

    // nx::fourier_interpolation_correction_2d(output, output, {.interp = interp});
    // noa::write_image(output, "~/tmp/noa/output.mrc");

    auto ra = noa::empty<f32, 1>(257);
    nx::rotational_average<"fc2h">(output, output.shape(), ra, {});
    noa::write_image(ra, "~/tmp/noa/ra.mrc");
}

TEMPLATE_TEST_CASE("xform::fourier_interpolation_correction, default center", "", noa::types::f32, noa::types::f64) {
    // The default center (N//2) used to be lost for f32: the f64 sentinel was cast to f32 before the comparison.
    using namespace noa::types;
    namespace nx = noa::xform;
    const auto shape = Shape<isize, 2>{16, 12};
    const auto input = noa::random<TestType, 2>(noa::Uniform<TestType>{1, 2}, shape);
    const auto output0 = noa::empty_like(input);
    const auto output1 = noa::empty_like(input);
    nx::fourier_interpolation_correction<2>(input, output0, {.interp = nx::Interp::LINEAR});
    nx::fourier_interpolation_correction<2>(input, output1, {
        .interp = nx::Interp::LINEAR, .center = Vec<f64, 2>{8, 6}});
    const auto span0 = output0.span();
    const auto span1 = output1.span();
    for (isize y{}; y < shape[0]; ++y) {
        for (isize x{}; x < shape[1]; ++x) {
            REQUIRE(std::isfinite(span0(y, x)));
            REQUIRE(span0(y, x) == span1(y, x));
        }
    }
}
