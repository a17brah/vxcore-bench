#pragma once

/// Reductions for code written against one batch: the canonical sum (<vx/fold.hpp>) of a function over spans, at the
/// speed of batches and with the bits of the plain definition on every width.
///
///     double pv = vx::sum([r](const auto& t, const auto& cf) { return cf * vx::math::exp(-r * t); }, times, flows);
///     vx::Moments m = vx::moments([](const auto& s) { return max(s - 100.0, 0.0); }, spots);
///
/// `fn` is called on batches only, as in `vx::map`: whole batches, then one more batch for the last elements, loaded
/// with `load_first` (the lanes past the end hold zero and their results are dropped). The values `fn` gives are then
/// added in the canonical order, so the result is `vx::fold::sum` of the values `fn(Batch(x[i]))[0]`, whatever the
/// width. When `fn` is exact (sums, products, `fma`), that is the same bits on every target; a function of
/// <vx/math.hpp> agrees across targets within its accuracy band, and the fold adds nothing to that.
///
/// The fold adds one chunk of 4 after the other, so a sum runs at about one element per cycle on any width: the order
/// is the price of reproducibility. A heavy `fn` (an `exp`, a payoff) is computed at full width.
///
/// These are templates: they run at the width of the file that calls them. The reductions of <vx/array.hpp> are
/// compiled into vxcore for every target.

#include "vx/base/config.hpp"
#include "vx/base/error.hpp"
#include "vx/fold.hpp"
#include "vx/simd/batch.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>

VX_TARGET_BEGIN

namespace detail {

    /// A batch of 4 lanes on this target, one lane per chunk: the moments accumulate 4 chunks side by side.
#if VX_HAS_AVX2
    using ChunkAbi = abi::Avx2;
#else
    using ChunkAbi = abi::Pair<abi::Pair<abi::Scalar>>;
#endif

    template<class... In>
    std::size_t common_size(const char* function, std::size_t n, const In&... ins) {
        const std::size_t sizes[] = {std::span<const double>(ins).size()..., n};
        for (const std::size_t s : sizes) {
            if (s != n) {
                errors::throw_size_mismatch(function, n, s);
            }
        }
        return n;
    }

    /// Adds the chunks of `b[0..m)` to `acc` in order, `m` a multiple of 4.
    VX_INLINE double add_chunks(double acc, const double* b, std::size_t m) noexcept {
        for (std::size_t g = 0; g < m; g += fold::chunk) {
            acc += (b[g] + b[g + 1]) + (b[g + 2] + b[g + 3]);
        }
        return acc;
    }

    /// The canonical sum of `fn(in...)` over `[0, n)`; with `Store`, the values are written to `out` as well.
    template<class V, bool Store, class Fn, class... P>
    VX_INLINE double sum_loop(double* out, std::size_t n, Fn& fn, const P*... in) {
        constexpr std::size_t L = V::lanes;
        double acc = 0.0;
        std::size_t i = 0;
        if constexpr (L == fold::chunk) {
            // A batch is a chunk, and reduce_add of 4 lanes is the chunk's tree (x0 + x1) + (x2 + x3).
            for (; i + L <= n; i += L) {
                const V v(fn(V::load(in + i)...));
                if constexpr (Store) {
                    v.store(out + i);
                }
                acc += reduce_add(v);
            }
            if (i < n) {
                const std::size_t m = n - i;
                const V v(fn(V::load_first(in + i, m)...));
                if constexpr (Store) {
                    v.store_first(out + i, m);
                }
                // A missing element counts as 0.0, not as fn(0).
                acc += reduce_add(select(V::mask_type::first(m), v, V(0.0)));
            }
            return acc;
        }
        constexpr std::size_t K = L < fold::chunk ? fold::chunk : L; // a block: whole batches and whole chunks
        static_assert(K % L == 0 && K % fold::chunk == 0);
        alignas(64) double buf[K];
        for (; i + K <= n; i += K) {
            for (std::size_t j = 0; j < K; j += L) {
                const V v(fn(V::load(in + i + j)...));
                if constexpr (Store) {
                    v.store(out + i + j);
                }
                v.store_aligned(buf + j);
            }
            acc = add_chunks(acc, buf, K);
        }
        if (i < n) {
            const std::size_t r = n - i;
            for (std::size_t j = 0; j < K; j += L) {
                const std::size_t m = j < r ? std::min(L, r - j) : 0;
                V v(0.0);
                if (m != 0) {
                    v = V(fn(V::load_first(in + i + j, m)...));
                    if constexpr (Store) {
                        v.store_first(out + i + j, m);
                    }
                    v = select(V::mask_type::first(m), v, V(0.0)); // a missing element counts as 0.0, not as fn(0)
                }
                v.store_aligned(buf + j);
            }
            // The chunks past the end are zeros, and adding a zero changes nothing: `acc` starts at +0, so it is never
            // -0, and `x + 0 == x` for every other value. The whole block is folded, with a bound the compiler knows.
            acc = add_chunks(acc, buf, K);
        }
        return acc;
    }

    /// Merges the 4 whole chunks `x[0..16)` into `acc`, which holds `before` samples: the bits of 4 `Moments` filled by
    /// `add` and merged by `combine`, computed with one chunk per lane.
    VX_INLINE void combine_chunks(Moments& acc, const double* x, double before) noexcept {
        using C = Batch<double, ChunkAbi>;
        const auto column = [x](std::size_t k) { return C::generate([x, k](std::size_t q) { return x[4 * q + k]; }); };
        const C zero(0.0);
        // Moments::add on (x0, x1, x2, x3), each step in every lane. Dividing by 1, 2 or 4 is exact, so those
        // divisions are written as the products that give the same bits.
        const C shift = column(0);
        const C y0 = shift - shift;
        const C d0 = y0 - zero;
        C mean = zero + d0;
        C m2 = fma(d0, y0 - mean, zero);
        const C y1 = column(1) - shift;
        const C d1 = y1 - mean;
        mean = mean + d1 * C(0.5);
        m2 = fma(d1, y1 - mean, m2);
        const C y2 = column(2) - shift;
        const C d2 = y2 - mean;
        mean = mean + d2 / C(3.0);
        m2 = fma(d2, y2 - mean, m2);
        const C y3 = column(3) - shift;
        const C d3 = y3 - mean;
        mean = mean + d3 * C(0.25);
        m2 = fma(d3, y3 - mean, m2);

        // Moments::combine in chunk order. Everything but the chain through acc.mean and acc.m2 is computed in lanes:
        // the origin is x[0] of the first chunk ever, the counts are exact.
        const double origin = before == 0.0 ? x[0] : acc.shift;
        const C b_mean = (shift - C(origin)) + mean;
        const C n = C(before) + C::iota() * C(4.0);
        const C nt = n + C(4.0);
        const C w_mean = C(4.0) / nt;
        const C w_m2 = (n * C(4.0)) / nt;
        alignas(64) double sh[4], mn[4], bm[4], q2[4], wm[4], w2[4];
        shift.store_aligned(sh);
        mean.store_aligned(mn);
        b_mean.store_aligned(bm);
        m2.store_aligned(q2);
        w_mean.store_aligned(wm);
        w_m2.store_aligned(w2);
        for (std::size_t q = 0; q < 4; ++q) {
            if (acc.n == 0.0) {
                acc = Moments{4.0, sh[q], mn[q], q2[q]};
                continue;
            }
            const double delta = bm[q] - acc.mean;
            acc.mean = std::fma(delta, wm[q], acc.mean);
            const double dd = delta * delta;
            acc.m2 = acc.m2 + std::fma(dd, w2[q], q2[q]);
            acc.n = acc.n + 4.0;
        }
    }

    /// The canonical moments of `fn(in...)` over `[0, n)`.
    template<class V, class Fn, class... P>
    VX_INLINE Moments moments_loop(std::size_t n, Fn& fn, const P*... in) {
        constexpr std::size_t L = V::lanes;
        constexpr std::size_t G = 4 * fold::chunk; // four chunks, one per lane of a ChunkAbi batch
        constexpr std::size_t K = L < G ? G : L;
        static_assert(K % L == 0 && K % G == 0);
        alignas(64) double buf[K] = {};
        Moments acc{};
        std::size_t i = 0;
        for (; i + K <= n; i += K) {
            for (std::size_t j = 0; j < K; j += L) {
                V(fn(V::load(in + i + j)...)).store_aligned(buf + j);
            }
            for (std::size_t g = 0; g < K; g += G) {
                combine_chunks(acc, buf + g, acc.n);
            }
        }
        if (i < n) {
            const std::size_t r = n - i;
            for (std::size_t j = 0; j < r; j += L) {
                V(fn(V::load_first(in + i + j, std::min(L, r - j))...)).store_aligned(buf + j);
            }
            for (std::size_t g = 0; g < r; g += fold::chunk) {
                Moments c{};
                for (std::size_t k = g; k < std::min(g + fold::chunk, r); ++k) {
                    c.add(buf[k]);
                }
                acc.combine(c);
            }
        }
        return acc;
    }

} // namespace detail

/// The canonical sum of `fn(ins[i]...)` over every `i`, with `fn` called on `Batch<double, Abi>` (see the header
/// comment). Every input has the size of the first, or `vx::Error` `array.size_mismatch` is thrown. `0.0` for empty
/// spans.
template<class Abi = abi::Native, class Fn, class In0, class... In>
    requires(std::convertible_to<const In0&, std::span<const double>> &&
             (std::convertible_to<const In&, std::span<const double>> && ...))
[[nodiscard]] double sum(Fn&& fn, const In0& in0, const In&... ins) {
    const std::size_t n = detail::common_size("vx::sum", std::span<const double>(in0).size(), ins...);
    return detail::sum_loop<Batch<double, Abi>, false>(nullptr, n, fn, std::span<const double>(in0).data(),
                                                       std::span<const double>(ins).data()...);
}

/// `vx::map(out, fn, ins...)` that also returns the canonical sum of the values written, in one pass.
template<class Abi = abi::Native, class Fn, class... In>
    requires(std::convertible_to<const In&, std::span<const double>> && ...)
double map_sum(std::span<double> out, Fn&& fn, const In&... ins) {
    const std::size_t n = detail::common_size("vx::map_sum", out.size(), ins...);
    return detail::sum_loop<Batch<double, Abi>, true>(out.data(), n, fn, std::span<const double>(ins).data()...);
}

/// The canonical moments (`vx::fold::moments`) of `fn(ins[i]...)` over every `i`, with `fn` called on
/// `Batch<double, Abi>`. Sizes as for `sum`.
template<class Abi = abi::Native, class Fn, class In0, class... In>
    requires(std::convertible_to<const In0&, std::span<const double>> &&
             (std::convertible_to<const In&, std::span<const double>> && ...))
[[nodiscard]] Moments moments(Fn&& fn, const In0& in0, const In&... ins) {
    const std::size_t n = detail::common_size("vx::moments", std::span<const double>(in0).size(), ins...);
    return detail::moments_loop<Batch<double, Abi>>(n, fn, std::span<const double>(in0).data(),
                                                    std::span<const double>(ins).data()...);
}

VX_TARGET_END
