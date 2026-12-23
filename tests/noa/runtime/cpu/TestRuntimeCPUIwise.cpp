#include <algorithm>
#include <vector>

#include <omp.h>

#include <noa/runtime/cpu/Iwise.hpp>
#include <noa/runtime/core/Accessor.hpp>
#include <noa/runtime/core/Span.hpp>

#include "Catch.hpp"
#include "Utils.hpp"

namespace {
    struct Tracked {
        std::array<int, 3> count{};
        constexpr Tracked() { count[0] += 1; }
        constexpr Tracked(const Tracked& t) : count(t.count) { count[1] += 1; }
        constexpr Tracked(Tracked&& t)  noexcept : count(t.count) { count[2] += 1; }
    };
}

TEST_CASE("runtime::cpu::iwise") {
    using namespace noa::types;
    using noa::AccessorContiguous;
    using noa::cpu::iwise;

    AND_THEN("check operator") {
        const auto shape = Shape<i64, 1>{2};
        std::array<int, 3> value[2];

        struct Op {
            Tracked tracked;
            std::array<int, 3>* ptr;

            constexpr void operator()(i64 i) const {
                ptr[i] = tracked.count;
            }
        };
        auto op0 = Op{Tracked(), value};

        iwise(shape, op0); // operator is copied once to the kernel
        REQUIRE((value[0][0] == 1 and value[0][1] == 1 and value[0][2] == 0));
        REQUIRE((value[1][0] == 1 and value[1][1] == 1 and value[1][2] == 0));

        iwise(shape, std::move(op0)); // operator is moved once into the kernel
        REQUIRE((value[0][0] == 1 and value[0][1] == 0 and value[0][2] == 1));
        REQUIRE((value[1][0] == 1 and value[1][1] == 0 and value[1][2] == 1));
    }

    AND_THEN("1d") {
        const auto shape = Shape<i64, 1>{100};
        const auto elements = shape.n_elements();

        const auto buffer = std::make_unique<i32[]>(static_cast<size_t>(elements));
        iwise(shape, [ptr = buffer.get()](i64 i) { ptr[i] = static_cast<i32>(i); });

        const auto expected = std::make_unique<i32[]>(static_cast<size_t>(elements));
        for (i32 i{}; auto& e: Span(expected.get(), elements))
            e = i++;

        REQUIRE(test::allclose_abs(buffer.get(), expected.get(), elements, 1e-6));
    }

    AND_THEN("2d") {
        const auto shape = Shape<i64, 2>{10, 10};
        const auto elements = shape.n_elements();

        const auto buffer = std::make_unique<i32[]>(static_cast<size_t>(elements));
        const auto accessor = AccessorContiguous<i32, 2, i64>(buffer.get(), shape.strides());
        iwise(shape, [=](i64 i, i64 j) { accessor(i, j) = static_cast<i32>(i * 10 + j); });

        const auto expected = std::make_unique<i32[]>(static_cast<size_t>(elements));
        for (i32 i{}; auto& e: Span(expected.get(), elements))
            e = i++;

        REQUIRE(test::allclose_abs(buffer.get(), expected.get(), elements, 0));
    }

    AND_THEN("3d") {
        const auto shape = Shape<i64, 3>{10, 10, 10};
        const auto elements = shape.n_elements();

        const auto buffer = std::make_unique<i32[]>(static_cast<size_t>(elements));
        const auto accessor = AccessorContiguous<i32, 3, i64>(buffer.get(), shape.strides());
        iwise(shape, [=, i = 0](const Vec<i64, 3>& indices) mutable { accessor(indices) = i++; });

        const auto expected = std::make_unique<i32[]>(static_cast<size_t>(elements));
        for (i32 i{}; auto& e: Span(expected.get(), elements))
            e = i++;

        REQUIRE(test::allclose_abs(buffer.get(), expected.get(), elements, 0));
    }

    AND_THEN("4d") {
        const auto shape = Shape<i64, 4>{10, 10, 10, 10};
        const auto elements = shape.n_elements();

        const auto buffer = std::make_unique<i32[]>(static_cast<size_t>(elements));
        const auto accessor = AccessorContiguous<i32, 4, i64>(buffer.get(), shape.strides());
        iwise(shape, [=, i = 0](Vec<i64, 4> indices) mutable { accessor(indices) = i++; });

        const auto expected = std::make_unique<i32[]>(static_cast<size_t>(elements));
        for (i32 i{}; auto& e: Span(expected.get(), elements))
            e = i++;

        REQUIRE(test::allclose_abs(buffer.get(), expected.get(), elements, 0));
    }
}

TEMPLATE_TEST_CASE("runtime::cpu::iwise, parallel", "", noa::types::i32, noa::types::i64) {
    using namespace noa::types;

    // Every index should be visited once, by the same thread as with a static schedule,
    // and each thread should go through its indices in the rightmost order.
    auto run = []<usize N>(const Shape<TestType, N>& shape, i32 n_threads) {
        INFO("shape=" << shape << ", n_threads=" << n_threads);
        const auto n_elements = shape.n_elements();
        const auto strides = shape.strides();
        const auto size = static_cast<size_t>(n_elements);
        auto n_visits = std::vector<i32>(size, 0);
        auto threads = std::vector<i32>(size, -1);
        auto orders = std::vector<i32>(size, -1);

        noa::cpu::iwise<noa::cpu::IwiseConfig<1>>(
            shape, [&, order = 0](const Vec<TestType, N>& indices) mutable {
                const auto i = static_cast<size_t>(noa::offset_at(strides, indices));
                #pragma omp atomic
                n_visits[i] += 1;
                threads[i] = omp_get_thread_num();
                orders[i] = order++;
            }, n_threads);

        auto expected_threads = std::vector<i32>(size, -1);
        auto expected_orders = std::vector<i32>(size, -1);
        #pragma omp parallel num_threads(std::min(n_threads, static_cast<i32>(n_elements)))
        {
            i32 order{};
            #pragma omp for schedule(static)
            for (i64 i = 0; i < static_cast<i64>(n_elements); ++i) {
                expected_threads[static_cast<size_t>(i)] = omp_get_thread_num();
                expected_orders[static_cast<size_t>(i)] = order++;
            }
        }
        REQUIRE(n_visits == std::vector<i32>(size, 1));
        REQUIRE(threads == expected_threads);
        REQUIRE(orders == expected_orders);
    };

    for (i32 n_threads: {2, 3, 7, 16}) {
        run(Shape<TestType, 1>{101}, n_threads);
        run(Shape<TestType, 1>{3}, n_threads);
        run(Shape<TestType, 2>{13, 7}, n_threads);
        run(Shape<TestType, 2>{2, 1001}, n_threads);
        run(Shape<TestType, 2>{1001, 1}, n_threads);
        run(Shape<TestType, 3>{1, 1, 53}, n_threads);
        run(Shape<TestType, 3>{5, 1, 9}, n_threads);
        run(Shape<TestType, 4>{2, 3, 5, 7}, n_threads);
        run(Shape<TestType, 4>{1, 11, 1, 13}, n_threads);
        run(Shape<TestType, 5>{2, 3, 1, 5, 3}, n_threads);
        run(Shape<TestType, 6>{2, 3, 2, 1, 3, 5}, n_threads);
    }
}
