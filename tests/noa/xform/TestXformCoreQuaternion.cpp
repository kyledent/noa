#include <random>

#include <noa/xform/core/Euler.hpp>
#include <noa/xform/core/Quaternion.hpp>
#include <noa/xform/core/Transform.hpp>

#include "Catch.hpp"

TEST_CASE("xform::Quaternion") {
    using namespace ::noa::types;
    using namespace ::noa::xform;

    AND_THEN("new") {
        auto q0 = Quaternion<f64>::from_coefficients(1, 2, 3, 4);
        REQUIRE(q0.to_coefficients() == Vec{1., 2., 3., 4.});
        REQUIRE((q0.z == 1 and q0.y == 2 and q0.x == 3 and q0.w == 4));
        REQUIRE((q0 == Quaternion<f64>{.z=1, .y=2, .x=3, .w=4}));
    }

    AND_THEN("rotate") {
        auto m = rotate_z(noa::deg2rad(90.));
        auto v = Vec{0., 0., 1.};

        auto a0 = m * v;
        REQUIRE(noa::allclose(a0, Vec{0., 1., 0.}));

        auto q1 = Quaternion<f64>::from_matrix(m);
        auto a1 = q1 * Quaternion<f64>::from_coefficients(v.push_back(0)) * q1.conj();
        auto a2 = q1.rotate(v);

        REQUIRE(noa::allclose(a1.to_coefficients(), Vec{0., 1., 0., 0.}));
        REQUIRE(noa::allclose(a2, Vec{0., 1., 0.}));
    }

    AND_THEN("rotations") {
        auto dev = std::random_device{};
        auto rng = std::mt19937(dev());
        auto distribution = std::uniform_real_distribution(-1., 1.);

        for (int i = 0; i < 1000; ++i) {
            const auto euler_angles = Vec{distribution(rng), distribution(rng), distribution(rng)};
            const auto rotation_matrix = euler2matrix(euler_angles);
            const auto quaternion = Quaternion<f64>::from_matrix(rotation_matrix);

            const auto v = Vec{distribution(rng), distribution(rng), distribution(rng)};
            const auto v0 = rotation_matrix * v;
            const auto v1 = quaternion.rotate(v);
            const auto v2 =
                (quaternion * Quaternion<f64>::from_coefficients(v.push_back(0)) * quaternion.conj())
                .to_coefficients().pop_back();
            const auto v3 = quaternion.to_matrix() * v;

            REQUIRE(noa::allclose(v0, v1));
            REQUIRE(noa::allclose(v0, v2));
            REQUIRE(noa::allclose(v0, v3));
        }
    }
}

TEST_CASE("xform::Quaternion::from_matrix, rotations by pi") {
    // For a half turn the off-diagonal differences that used to give the signs are all zero, so every imaginary
    // part came out non-negative (a half turn about (x, y) = (1, -1)/sqrt(2) became one about (1, 1)/sqrt(2)).
    using namespace ::noa::types;
    using noa::xform::Quaternion;
    const f64 s = 1 / std::sqrt(2.);
    const Vec<f64, 3> axes_zyx[]{{0, -s, s}, {s, s, 0}, {-s, 0, s}, {0, 0, 1}, {1, 0, 0}, {0.6, -0.8, 0}};
    for (const auto& axis: axes_zyx) {
        const auto expected = Quaternion<f64>::from_coefficients(Vec<f64, 4>{axis[0], axis[1], axis[2], 0});
        const auto matrix = expected.to_matrix();
        const auto got = Quaternion<f64>::from_matrix(matrix);
        INFO(axis);
        // q and -q are the same rotation.
        const f64 same = std::abs(got.z - expected.z) + std::abs(got.y - expected.y) +
                         std::abs(got.x - expected.x) + std::abs(got.w - expected.w);
        const f64 opposite = std::abs(got.z + expected.z) + std::abs(got.y + expected.y) +
                             std::abs(got.x + expected.x) + std::abs(got.w + expected.w);
        REQUIRE(std::min(same, opposite) < 1e-12);
        REQUIRE(noa::allclose(got.to_matrix(), matrix, 1e-12));
    }
}
