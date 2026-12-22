#pragma once

/// The canonical fold: the one order in which vxcore adds the elements of a span, so that a sum, a dot product or a
/// mean has the same bits at every width, on every target and at every optimization level. These are the definitions,
/// in plain C++; `vx::sum`, `vx::moments` (<vx/reduce.hpp>) and the reductions of <vx/array.hpp> compute the same bits
/// at the speed of batches.
///
/// 1. `[0, n)` is cut into chunks of `fold::chunk` = 4 consecutive elements; the last chunk may be short.
/// 2. A chunk is added with the fixed tree `(x0 + x1) + (x2 + x3)`, a missing element counting as `0.0`.
/// 3. The chunk sums are added one after the other in ascending order, starting from `0.0`.
///
/// A lane-major fold (each lane sums its own elements, the lanes are added last) depends on the width: eight 0.1s sum
/// to 0.8 with 4 lanes and to 0.7999999999999999 with 8. This definition is Vector's (`vx::mc::canonical_fold`), kept
/// so that every number Vector reduces keeps its bits. A sum split at a multiple of 4 is the sum of its two parts.
///
/// The moments use the same chunks: one shifted Welford accumulator per chunk, merged in chunk order by the
/// Chan-Golub-LeVeque formula (`Moments::combine`).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace vx {

    /// Count, mean and second central moment of a sample, accumulated so that the result does not depend on the
    /// optimization level (every multiply-add is an explicit `fma`). Vector's `vx::math::MomentAccum`, the same bits.
    ///
    /// The first sample becomes the origin `shift` and later samples are centred on it, so that `x - mean` does not
    /// subtract two large numbers; `mean` is the mean of the shifted samples (use `mean_value()`). `add` runs in sample
    /// order and `combine` in chunk or block order: the result is then a function of the samples and that order only.
    struct Moments {
        double n{0.0};     ///< the number of samples, as a double (it only divides)
        double shift{0.0}; ///< the first sample this accumulator saw
        double mean{0.0};  ///< the mean of `x - shift`: internal, see `mean_value()`
        double m2{0.0};    ///< sum of `(x - mean_value())^2`

        constexpr void add(double x) noexcept {
            if (n == 0.0) {
                shift = x;
            }
            const double y = x - shift;
            n += 1.0;
            const double delta = y - mean;
            mean += delta / n;
            m2 = std::fma(delta, y - mean, m2);
        }

        /// Merges `b`, the moments of the samples that follow this accumulator's (Chan, Golub and LeVeque).
        constexpr void combine(const Moments& b) noexcept {
            if (b.n == 0.0) {
                return;
            }
            if (n == 0.0) {
                *this = b;
                return;
            }
            const double b_mean = (b.shift - shift) + b.mean;
            const double nt = n + b.n;
            const double delta = b_mean - mean;
            mean = std::fma(delta, b.n / nt, mean);
            const double dd = delta * delta;
            m2 = m2 + std::fma(dd, (n * b.n) / nt, b.m2);
            n = nt;
        }

        /// The mean of the samples; 0 for no sample.
        [[nodiscard]] constexpr double mean_value() const noexcept { return shift + mean; }

        /// The population variance, `m2 / n`; 0 for no sample.
        [[nodiscard]] constexpr double variance() const noexcept { return n > 0.0 ? m2 / n : 0.0; }

        /// `sqrt(m2) / n`, the standard error of the mean with the population variance (what Vector's Monte Carlo
        /// producers report). 0 for no sample.
        [[nodiscard]] double std_error() const noexcept { return n > 0.0 ? std::sqrt(std::max(m2, 0.0)) / n : 0.0; }
    };

    namespace fold {

        /// The number of elements in a chunk. Changing it changes every reduced number of vxcore and Vector.
        inline constexpr std::size_t chunk = 4;

        /// `(x0 + x1) + (x2 + x3)` over `x[0..m)`, `m` from 1 to 4, a missing element counting as `0.0`.
        [[nodiscard]] constexpr double chunk_sum(const double* x, std::size_t m) noexcept {
            const double x0 = m > 0 ? x[0] : 0.0;
            const double x1 = m > 1 ? x[1] : 0.0;
            const double x2 = m > 2 ? x[2] : 0.0;
            const double x3 = m > 3 ? x[3] : 0.0;
            return (x0 + x1) + (x2 + x3);
        }

        /// The canonical sum of `x`; `0.0` for an empty span.
        [[nodiscard]] constexpr double sum(std::span<const double> x) noexcept {
            double acc = 0.0;
            for (std::size_t i = 0; i < x.size(); i += chunk) {
                acc += chunk_sum(x.data() + i, std::min(chunk, x.size() - i));
            }
            return acc;
        }

        /// The canonical moments of `x`: one `Moments` per chunk, combined in chunk order.
        [[nodiscard]] constexpr Moments moments(std::span<const double> x) noexcept {
            Moments acc{};
            for (std::size_t i = 0; i < x.size(); i += chunk) {
                Moments c{};
                for (std::size_t j = i; j < std::min(i + chunk, x.size()); ++j) {
                    c.add(x[j]);
                }
                acc.combine(c);
            }
            return acc;
        }

    } // namespace fold

} // namespace vx
