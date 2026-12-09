#include "noa/xform/core/Interpolation.hpp"
#include "noa/runtime/core/Span.hpp"

#include "Catch.hpp"
#include "Utils.hpp"

TEST_CASE("xform::Interpolator") {
    using namespace noa;

    auto shape = Shape3{3, 64, 64};
    auto buffer = test::random<f32>(shape.n_elements(), test::Randomizer<f32>(-10, 10));
    auto data = Span<f32, 3>{buffer.get(), shape};

    using interpolator_t = const nx::Interpolator<nx::Interp::CUBIC, Border::ZERO, 2, isize>;
    auto op = interpolator_t(data.shape().pop_front());

    [[maybe_unused]] auto coordinate = Vec<f64, 2>{1, 1};
    [[maybe_unused]] auto interpolated_value_batch0 = op.get(data[0], coordinate);
    [[maybe_unused]] auto interpolated_value_batch2 = op.get(data[1], coordinate, data.shape().pop_front());
}

TEMPLATE_TEST_CASE("xform::interpolation_weight<LANCZOS>", "", float, double) {
    using namespace noa;
    {
        Vec<TestType, 1> a{std::numeric_limits<TestType>::epsilon()};
        for ([[maybe_unused]] auto _: noa::irange(10)) {
            for (auto c: nx::interpolation_weights<nx::Interp::LANCZOS4, decltype(a)>(a))
                REQUIRE(noa::is_finite(c[0]));

            for (auto c: nx::interpolation_weights<nx::Interp::LANCZOS6, decltype(a)>(a))
                REQUIRE(noa::is_finite(c[0]));

            for (auto c: nx::interpolation_weights<nx::Interp::LANCZOS8, decltype(a)>(a))
                REQUIRE(noa::is_finite(c[0]));

            a[0] = std::nextafter(a[0], TestType{1.});
        }
    }
    {
        Vec<TestType, 1> a{1};
        for ([[maybe_unused]] auto _: noa::irange(10)) {
            for (auto c: nx::interpolation_weights<nx::Interp::LANCZOS4, decltype(a)>(a))
                REQUIRE(noa::is_finite(c[0]));

            for (auto c: nx::interpolation_weights<nx::Interp::LANCZOS6, decltype(a)>(a))
                REQUIRE(noa::is_finite(c[0]));

            for (auto c: nx::interpolation_weights<nx::Interp::LANCZOS8, decltype(a)>(a))
                REQUIRE(noa::is_finite(c[0]));

            a[0] = std::nextafter(a[0], TestType{0.});
        }
    }
}

TEST_CASE("xform::InterpSet") {
    using namespace noa;

    {
        auto interps = nx::InterpSet::all();
        REQUIRE(interps[nx::Interp::LINEAR] == true);
        REQUIRE(interps[nx::Interp::LANCZOS8_FAST] == true);
        REQUIRE(interps.bits == 0xFFFF);
        interps[nx::Interp::LINEAR] = false;
        REQUIRE(interps[nx::Interp::LINEAR] == false);
    }
    {
        auto interps = nx::InterpSet::none().enable_fasts();
        REQUIRE(interps[nx::Interp::NEAREST] == false);
        REQUIRE(interps[nx::Interp::LANCZOS8] == false);
        REQUIRE(interps[nx::Interp::NEAREST_FAST] == true);
        REQUIRE(interps[nx::Interp::LANCZOS8_FAST] == true);
        interps = nx::InterpSet::all().disable_fasts();
        REQUIRE(interps[nx::Interp::NEAREST] == true);
        REQUIRE(interps[nx::Interp::LANCZOS8] == true);
        REQUIRE(interps[nx::Interp::NEAREST_FAST] == false);
        REQUIRE(interps[nx::Interp::LANCZOS8_FAST] == false);
    }
    {
        constexpr auto interps = nx::InterpSet::none_but(nx::Interp::LINEAR, nx::Interp::CUBIC);
        REQUIRE(interps[nx::Interp::LINEAR] == true);
        REQUIRE(interps[nx::Interp::CUBIC] == true);
        REQUIRE(interps[nx::Interp::NEAREST] == false);
        REQUIRE(interps[nx::Interp::LINEAR_FAST] == false);
    }
}

#include <noa/xform/CubicBSplinePrefilter.hpp>

TEST_CASE("xform::details::BSplinePrefilter1d, single sample") {
    // With mirrored boundaries, the cubic B-spline coefficient of a single sample is the sample itself. The causal
    // initialisation used to scale it by 4*sqrt(3)-6 (0.928), e.g. along the singleton axis of a (1,H,W) volume.
    using filter_t = noa::xform::details::BSplinePrefilter1d<noa::f32, noa::isize>;
    noa::f32 inplace = 3.5f;
    filter_t::filter_inplace(&inplace, 1, 1);
    REQUIRE(inplace == 3.5f);

    const noa::f32 input = -2.25f;
    noa::f32 output = 0;
    filter_t::filter(&input, 1, &output, 1, 1);
    REQUIRE(output == -2.25f);
}
