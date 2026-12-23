#pragma once

#include <omp.h>
#include <utility>

#include "noa/runtime/core/Shape.hpp"

namespace noa::cpu::details {
    /// Work-sharing nd-loop, to call within an OpenMP parallel region. Each thread of the team should call this function.
    /// The indices are divided between the threads like "omp for collapse(N) schedule(static)" would, but the leading
    /// indices are only updated once per row. With "omp for collapse(N)", all the indices are updated at every iteration,
    /// which is slow and can prevent compilers from vectorizing the innermost loop.
    /// \warning As opposed to "omp for", there is no barrier at the end of the loop.
    template<typename Index, usize N, usize A, typename F>
    inline void static_for(const Vec<Index, N, A>& shape, F&& func) {
        const auto n_threads = static_cast<isize>(omp_get_num_threads());
        const auto thread = static_cast<isize>(omp_get_thread_num());
        const auto n_elements = Shape<isize, N>{shape.template as<isize>()}.n_elements();
        const auto remainder = n_elements % n_threads;
        auto n_remaining = n_elements / n_threads;
        auto offset = thread * n_remaining + min(thread, remainder);
        n_remaining += thread < remainder;

        // Get the first index of this thread.
        auto indices = Vec<Index, N>{};
        for (usize i = N; i-- > 0 and n_remaining > 0;) {
            const auto size = static_cast<isize>(shape[i]);
            indices[i] = static_cast<Index>(offset % size);
            offset /= size;
        }

        [&]<usize... I>(std::index_sequence<I...>) {
            while (n_remaining > 0) {
                const auto row = indices; // local copy, so that it is known to be constant within the row
                const auto begin = row[N - 1];
                const auto length = min(static_cast<isize>(shape[N - 1] - begin), n_remaining);
                const auto end = static_cast<Index>(static_cast<isize>(begin) + length);
                for (Index n = begin; n < end; ++n)
                    func(row[I]..., n);
                n_remaining -= length;

                // Go to the start of the next row.
                indices[N - 1] = 0;
                for (usize i = N - 1; i-- > 0;) {
                    if (++indices[i] < shape[i])
                        break;
                    indices[i] = 0;
                }
            }
        }(std::make_index_sequence<N - 1>{});
    }
}
