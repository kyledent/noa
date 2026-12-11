#include "noa/xform/core/Interpolation.hpp"
#include "noa/runtime/core/Span.hpp"
#include "noa/fft/core/Frequency.hpp"

#include <random>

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

namespace {
    // Every sample the spectrum interpolation reads for a window that is_interpolation_spectrum_window_inbound
    // accepts must be inbound. Samples are flipped to the conjugate one by one (x < 0) for non-redundant inputs when
    // the frequency is not flipped early, and never for redundant inputs.
    template<noa::xform::Interp INTERP, bool IS_RFFT, size_t N>
    auto count_accepted_windows_reading_outside(const noa::Shape<noa::isize, N>& shape, int n_draws) {
        using namespace noa::types;
        constexpr isize SIZE = INTERP.window_size();
        constexpr isize START = -(SIZE - 1) / 2;
        isize n_samples = 1;
        for (size_t i{}; i < N; ++i)
            n_samples *= SIZE;
        const auto bounds = noa::fft::frequency_bounds<IS_RFFT>(shape);
        std::mt19937 rng(42);
        std::pair<int, int> accepted_outside{};
        for (int draw{}; draw < n_draws; ++draw) {
            Vec<f64, N> frequency;
            for (size_t i{}; i < N; ++i) {
                std::uniform_real_distribution<f64> dist(-static_cast<f64>(shape[i]) / 2 - 2,
                                                         static_cast<f64>(shape[i]) / 2 + 2);
                frequency[i] = dist(rng);
            }
            if (not noa::xform::is_interpolation_spectrum_window_inbound<INTERP, false, IS_RFFT>(bounds, frequency))
                continue;
            ++accepted_outside.first;
            const auto first = static_cast<Vec<isize, N>>(noa::floor(frequency));
            bool outside = false;
            for (isize w{}; w < n_samples; ++w) {
                Vec<isize, N> index;
                isize rest = w;
                for (size_t i{}; i < N; ++i) {
                    index[i] = first[i] + START + rest % SIZE;
                    rest /= SIZE;
                }
                if (IS_RFFT and index[N - 1] < 0)
                    index *= -1;
                for (size_t i{}; i < N; ++i)
                    if (index[i] < bounds.first[i] or index[i] > bounds.second[i])
                        outside = true;
            }
            if (outside)
                ++accepted_outside.second;
        }
        return accepted_outside;
    }
}

TEST_CASE("xform::is_interpolation_spectrum_window_inbound, every accepted sample is inbound") {
    using namespace noa::types;
    using noa::xform::Interp;

    // The case found by the NumPy port: 32^3, LANCZOS4, the window straddles x = 0 and reads y = 16 for x >= 0.
    const auto shape_32 = Shape<isize, 3>{32, 32, 32};
    const auto bounds_32 = noa::fft::frequency_bounds<true>(shape_32);
    REQUIRE_FALSE(noa::xform::is_interpolation_spectrum_window_inbound<Interp::LANCZOS4>(
        bounds_32, Vec<f64, 3>{0.134, 14.309, -0.481}));

    auto check = [&]<Interp INTERP>() {
        for (isize n: {32, 33, 64}) {
            INFO("interp=" << INTERP << " n=" << n);
            const auto shape2 = Shape<isize, 2>{n, n};
            const auto shape3 = Shape<isize, 3>{n, n, n};
            for (auto [accepted, outside]: {
                count_accepted_windows_reading_outside<INTERP, true>(shape2, 20000),
                count_accepted_windows_reading_outside<INTERP, false>(shape2, 20000),
                count_accepted_windows_reading_outside<INTERP, true>(shape3, 20000),
                count_accepted_windows_reading_outside<INTERP, false>(shape3, 20000),
            }) {
                REQUIRE(accepted > 0);
                REQUIRE(outside == 0);
            }
        }
    };
    check.operator()<Interp::CUBIC>();
    check.operator()<Interp::CUBIC_BSPLINE>();
    check.operator()<Interp::LANCZOS4>();
    check.operator()<Interp::LANCZOS6>();
    check.operator()<Interp::LANCZOS8>();
}
