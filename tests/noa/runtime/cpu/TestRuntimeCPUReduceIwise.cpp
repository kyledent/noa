#include <noa/runtime/cpu/ReduceIwise.hpp>

#include "Catch.hpp"

namespace {
    struct Tracked {
        std::array<int, 2> count{};
        Tracked() = default;
        Tracked(const Tracked& t) : count(t.count) { count[0] += 1; }
        Tracked(Tracked&& t)  noexcept : count(t.count) { count[1] += 1; }
    };
}

using namespace noa::types;
using noa::Accessor;
using noa::AccessorValue;
using noa::AccessorContiguous;
using noa::cpu::reduce_iwise;

TEST_CASE("runtime::cpu::reduce_iwise") {
    AND_THEN("simple 1d") {
        const auto shape = Shape<i64, 1>{100};
        const auto elements = shape.n_elements();

        const auto buffer = std::make_unique<f32[]>(static_cast<size_t>(elements));
        std::fill_n(buffer.get(), elements, 1);
        auto reduced = noa::make_tuple(AccessorValue<f64>(0.));
        auto output0 = noa::make_tuple(AccessorValue<Pair<i32, i32>>({0, 0}));
        auto output1 = noa::make_tuple(AccessorContiguous<Pair<i32, i32>, 1, i64>(output0[Tag<0>{}].get()));

        using accessor_t = AccessorContiguous<const f32, 1, i64>;
        struct reduce_op_t {
            accessor_t accessor;
            Tracked tracked{};

            void operator()(i64 i, f64& reduced) const {
                reduced += static_cast<f64>(accessor[i]);
            }
            void join(f64 to_reduce, f64& reduced) const {
                reduced += to_reduce;
            }
            void post(f64 reduced, Pair<i32, i32>& final) const {
                final.first = static_cast<i32>(reduced + tracked.count[0]);
                final.second = static_cast<i32>(reduced + tracked.count[1]);
            }
        } reduce_op{accessor_t(buffer.get())};

        reduce_iwise(shape, reduce_op, reduced, output0);
        REQUIRE(((output0[Tag<0>{}].ref().first == elements + 1) and
                 (output0[Tag<0>{}].ref().second == elements + 0)));

        reduce_iwise(shape, std::move(reduce_op), reduced, output1);
        REQUIRE(((output1[Tag<0>{}](0).first == elements + 0) and
                 (output1[Tag<0>{}](0).second == elements + 1)));
    }
}

TEST_CASE("runtime::cpu::reduce_iwise, parallel") {
    // Every index should be reduced once, and the initial value of every thread should be left untouched by the others.
    auto run = []<usize N>(const Shape<i64, N>& shape, i32 n_threads) {
        INFO("shape=" << shape << ", n_threads=" << n_threads);
        const auto strides = shape.strides();
        const auto n = shape.n_elements();
        struct Op {
            Strides<i64, N> strides;
            void operator()(const Vec<i64, N>& indices, i64& sum, i64& count) const {
                sum += noa::offset_at(strides, indices);
                count += 1;
            }
            static void join(i64 isum, i64 icount, i64& sum, i64& count) { sum += isum; count += icount; }
        };
        for (i32 repeat{}; repeat < 20; ++repeat) {
            auto reduced = noa::make_tuple(AccessorValue<i64>(0), AccessorValue<i64>(0));
            auto output = noa::make_tuple(AccessorValue<i64>(-1), AccessorValue<i64>(-1));
            reduce_iwise<noa::cpu::ReduceIwiseConfig<false, false, 2>>(shape, Op{strides}, reduced, output, n_threads);
            REQUIRE(output[Tag<0>{}].ref() == n * (n - 1) / 2);
            REQUIRE(output[Tag<1>{}].ref() == n);
        }
    };
    for (i32 n_threads: {1, 2, 3, 7, 16}) {
        run(Shape<i64, 1>{101}, n_threads);
        run(Shape<i64, 2>{2, 1001}, n_threads);
        run(Shape<i64, 2>{1001, 1}, n_threads);
        run(Shape<i64, 3>{5, 1, 9}, n_threads);
        run(Shape<i64, 4>{2, 3, 5, 7}, n_threads);
        run(Shape<i64, 5>{2, 3, 1, 5, 3}, n_threads);
        run(Shape<i64, 6>{2, 3, 2, 1, 3, 5}, n_threads);
    }
}
