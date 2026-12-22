#pragma once

/// Sorting and order statistics on `double`, scalar and header-only: a stable LSD radix sort over order-preserving
/// 64-bit keys, the matching stable `argsort`, Hyndman and Fan type 7 quantiles (the default of R and NumPy, estimated
/// from one or two selections rather than a full sort when a single quantile is wanted), and the manual backward
/// (adjoint) of the quantile map.
///
/// The total order is `-inf < ... < -0.0 < +0.0 < ... < +inf < NaN`. Every NaN, of either sign and any payload, maps
/// to the largest key, so all NaNs sort last in their input order with their bits unchanged. Equal finite and infinite
/// values keep their input order; `-0.0` and `+0.0` are distinct in the order because their keys differ.
///
/// The sort is Vector's (`vector/math/sort.hpp`, `vector/math/statistics.hpp`), with NaN given a defined position and
/// the byte passes skipped when every key is equal in that byte. The quantile value is defined by the type 7 rule:
/// for an ascending sample `s[0..n-1]` and `p` in `[0, 1]`, `h = (n - 1) p`, `j = floor(h)`, `g = h - j`, the value is
/// `s[j]` when `g == 0` or `s[j] == s[j + 1]`, and `fma(g, s[j + 1] - s[j], s[j])` otherwise (with `s[j] = -inf`, the
/// value is -inf unless `s[j + 1] = +inf`). An empty sample, a `p` that is NaN or outside `[0, 1]`, or a sample holding
/// a NaN gives NaN.

#include "vx/base/config.hpp"
#include "vx/base/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math {

    namespace detail {

        inline constexpr std::uint64_t kNanOrderKey = 0xFFFFFFFFFFFFFFFFULL;

        /// Order-preserving key: flip the sign bit for positive values and all bits for negative values, so the
        /// unsigned comparison matches the double order. Any NaN takes the largest key, after `+inf`.
        [[nodiscard]] inline std::uint64_t order_key(double d) noexcept {
            std::uint64_t u;
            std::memcpy(&u, &d, sizeof(u));
            if ((u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) {
                return kNanOrderKey;
            }
            const std::uint64_t mask =
                static_cast<std::uint64_t>(-static_cast<std::int64_t>(u >> 63)) | 0x8000000000000000ULL;
            return u ^ mask;
        }

        /// Stable comparison in the same total order as `order_key`, for the selection functions.
        struct OrderLess {
            [[nodiscard]] bool operator()(double a, double b) const noexcept { return order_key(a) < order_key(b); }
        };

        /// Stable insertion sort on `keys`, carrying `pay` in lockstep: the same output as the radix sort, without
        /// the scratch passes for tiny inputs (n < 64).
        template<class P>
        inline void insertion_sort_by_key(std::uint64_t* keys, P* pay, std::size_t n) noexcept {
            for (std::size_t i = 1; i < n; ++i) {
                const std::uint64_t k = keys[i];
                const P p = pay[i];
                std::size_t j = i;
                while (j > 0 && keys[j - 1] > k) {
                    keys[j] = keys[j - 1];
                    pay[j] = pay[j - 1];
                    --j;
                }
                keys[j] = k;
                pay[j] = p;
            }
        }

        /// Stable 8-pass LSD radix sort of `keys` ascending, carrying `pay` in lockstep. `tk`/`tp` are scratch of
        /// length n. A pass whose byte is the same in every key is skipped, so the result is left in the original
        /// arrays after an even number of passes and copied back after an odd number.
        template<class P>
        inline void radix_lsd(std::uint64_t* keys, P* pay, std::uint64_t* tk, P* tp, std::size_t n) noexcept {
            std::uint64_t* const k0 = keys;
            P* const p0 = pay;
            for (int shift = 0; shift < 64; shift += 8) {
                std::size_t count[256] = {};
                for (std::size_t i = 0; i < n; ++i) {
                    ++count[(keys[i] >> shift) & 0xFFu];
                }
                bool uniform = false;
                for (int b = 0; b < 256; ++b) {
                    if (count[b] == n) {
                        uniform = true;
                        break;
                    }
                }
                if (uniform) {
                    continue;
                }
                std::size_t offset[256];
                std::size_t sum = 0;
                for (int b = 0; b < 256; ++b) {
                    offset[b] = sum;
                    sum += count[b];
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t bkt = (keys[i] >> shift) & 0xFFu;
                    const std::size_t pos = offset[bkt]++;
                    tk[pos] = keys[i];
                    tp[pos] = pay[i];
                }
                std::swap(keys, tk);
                std::swap(pay, tp);
            }
            if (keys != k0) {
                for (std::size_t i = 0; i < n; ++i) {
                    k0[i] = keys[i];
                    p0[i] = pay[i];
                }
            }
        }

        template<class P>
        inline void sort_keys(std::uint64_t* keys, P* pay, std::uint64_t* tk, P* tp, std::size_t n) noexcept {
            if (n < 64) {
                insertion_sort_by_key(keys, pay, n);
            } else {
                radix_lsd(keys, pay, tk, tp, n);
            }
        }

        [[nodiscard]] inline double quiet_nan() noexcept { return std::numeric_limits<double>::quiet_NaN(); }

        [[nodiscard]] inline bool any_nan(std::span<const double> x) noexcept {
            for (const double v : x) {
                if (std::isnan(v)) {
                    return true;
                }
            }
            return false;
        }

        /// p is inside [0, 1]; false for NaN and for either infinity.
        [[nodiscard]] inline bool valid_probability(double p) noexcept { return p >= 0.0 && p <= 1.0; }

        struct QuantileLocation {
            std::size_t j;
            double g;
        };

        /// The type 7 position for n >= 1 and p in [0, 1]: h = (n - 1) p, j = floor(h), g = h - j.
        [[nodiscard]] inline QuantileLocation quantile_location(std::size_t n, double p) noexcept {
            const double h = static_cast<double>(n - 1) * p;
            const double fl = std::floor(h);
            return {static_cast<std::size_t>(fl), h - fl};
        }

        /// The type 7 blend of the order statistics `lo <= hi` with weight `g` in (0, 1): `lo + g (hi - lo)` in one
        /// rounding. Equal ends give that value (so +inf, +inf gives +inf, not NaN); a lower end of -inf gives -inf
        /// unless the upper end is +inf (then NaN: the blend has no value).
        [[nodiscard]] inline double type7_blend(double lo, double hi, double g) noexcept {
            if (lo == hi) {
                return lo;
            }
            if (lo == -std::numeric_limits<double>::infinity() && hi != std::numeric_limits<double>::infinity()) {
                return lo;
            }
            return std::fma(g, hi - lo, lo);
        }

        /// The type 7 value from an ascending sample with n >= 1, p in [0, 1] and no NaN.
        [[nodiscard]] inline double quantile_from_sorted(std::span<const double> s, double p) noexcept {
            const QuantileLocation q = quantile_location(s.size(), p);
            const double lo = s[q.j];
            if (q.g == 0.0 || q.j + 1 >= s.size()) {
                return lo;
            }
            return type7_blend(lo, s[q.j + 1], q.g);
        }

    } // namespace detail

    /// Sort `x` ascending in place in the total order (`-inf < ... < -0.0 < +0.0 < ... < +inf < NaN`). Stable:
    /// equal keys, including all NaNs (compared by key alone), keep their input order and their bits. For n < 64 a
    /// stable insertion sort on the same keys is used; otherwise the radix sort, skipping uniform byte passes.
    inline void sort_ascending(std::span<double> x) {
        const std::size_t n = x.size();
        if (n < 2) {
            return;
        }
        std::vector<std::uint64_t> keys(n), tk(n), pay(n), tp(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(&pay[i], &x[i], sizeof(double));
            keys[i] = detail::order_key(x[i]);
        }
        detail::sort_keys(keys.data(), pay.data(), tk.data(), tp.data(), n);
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(&x[i], &pay[i], sizeof(double));
        }
    }

    /// The indices that sort `x` ascending in the same total order as `sort_ascending`, stable: equal keys keep
    /// index order. `x` is unchanged. Precondition: `x.size() < 2^32` (the indices are 32-bit).
    [[nodiscard]] inline std::vector<std::uint32_t> argsort(std::span<const double> x) {
        const std::size_t n = x.size();
        std::vector<std::uint32_t> idx(n);
        for (std::size_t i = 0; i < n; ++i) {
            idx[i] = static_cast<std::uint32_t>(i);
        }
        if (n < 2) {
            return idx;
        }
        std::vector<std::uint64_t> keys(n), tk(n);
        std::vector<std::uint32_t> ti(n);
        for (std::size_t i = 0; i < n; ++i) {
            keys[i] = detail::order_key(x[i]);
        }
        detail::sort_keys(keys.data(), idx.data(), tk.data(), ti.data(), n);
        return idx;
    }

    /// The type 7 quantile of `x` at `p`, in O(n) with `std::nth_element` on a copy: select s[j], then the minimum
    /// of the part above j for s[j + 1]. Returns NaN when n == 0, p is NaN or outside [0, 1], or x holds a NaN.
    [[nodiscard]] inline double quantile(std::span<const double> x, double p) {
        const std::size_t n = x.size();
        if (n == 0 || !detail::valid_probability(p) || detail::any_nan(x)) {
            return detail::quiet_nan();
        }
        const detail::QuantileLocation q = detail::quantile_location(n, p);
        std::vector<double> s(x.begin(), x.end());
        const detail::OrderLess less;
        std::nth_element(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(q.j), s.end(), less);
        const double lo = s[q.j];
        if (q.g == 0.0 || q.j + 1 >= n) {
            return lo;
        }
        const double hi = *std::min_element(s.begin() + static_cast<std::ptrdiff_t>(q.j + 1), s.end(), less);
        return detail::type7_blend(lo, hi, q.g);
    }

    /// The type 7 quantile of `x` at each p in `ps`, written to `out` (which may be empty). Sorts one copy of `x`
    /// once with `sort_ascending`. Throws `vx::Error` `array.size_mismatch` when `ps.size() != out.size()`. Each
    /// entry is NaN when x is empty, x holds a NaN, or that p is NaN or outside [0, 1].
    inline void quantiles(std::span<const double> x, std::span<const double> ps, std::span<double> out) {
        if (ps.size() != out.size()) {
            vx::errors::throw_size_mismatch("vx::math::quantiles", ps.size(), out.size());
        }
        if (x.empty() || detail::any_nan(x)) {
            for (double& q : out) {
                q = detail::quiet_nan();
            }
            return;
        }
        std::vector<double> s(x.begin(), x.end());
        sort_ascending(s);
        for (std::size_t k = 0; k < ps.size(); ++k) {
            const double p = ps[k];
            out[k] = detail::valid_probability(p) ? detail::quantile_from_sorted(s, p) : detail::quiet_nan();
        }
    }

    /// The two order statistics and weight of one quantile, for the manual backward pass: in exact arithmetic the
    /// quantile equals `(1 - weight) * x[lo] + weight * x[hi]`. When g == 0, `lo == hi` and `weight == 0`. For the
    /// NaN cases (empty x, p NaN or outside [0, 1], x holding a NaN), `value` is NaN and lo, hi and weight are 0.
    struct QuantilePick {
        double value;   ///< exactly `quantile(x, p)`
        std::size_t lo; ///< index in x of the lower order statistic s[j]
        std::size_t hi; ///< index in x of the upper order statistic s[j + 1] (same as lo when g == 0)
        double weight;  ///< g, the interpolation weight on x[hi]
    };

    /// The quantile and the indices that produce it. The order statistics are identified by their indices in `x`
    /// with ties broken by index, so the key order is (value, index) and the result is deterministic.
    [[nodiscard]] inline QuantilePick quantile_pick(std::span<const double> x, double p) {
        const std::size_t n = x.size();
        if (n == 0 || !detail::valid_probability(p) || detail::any_nan(x)) {
            return {detail::quiet_nan(), 0, 0, 0.0};
        }
        const detail::QuantileLocation q = detail::quantile_location(n, p);
        std::vector<std::size_t> idx(n);
        for (std::size_t i = 0; i < n; ++i) {
            idx[i] = i;
        }
        const auto less = [&](std::size_t a, std::size_t b) {
            const std::uint64_t ka = detail::order_key(x[a]);
            const std::uint64_t kb = detail::order_key(x[b]);
            return ka < kb || (ka == kb && a < b);
        };
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(q.j), idx.end(), less);
        const std::size_t lo_idx = idx[q.j];
        const double lo = x[lo_idx];
        if (q.g == 0.0 || q.j + 1 >= n) {
            return {lo, lo_idx, lo_idx, 0.0};
        }
        const std::size_t hi_idx =
            *std::min_element(idx.begin() + static_cast<std::ptrdiff_t>(q.j + 1), idx.end(), less);
        const double hi = x[hi_idx];
        const double value = detail::type7_blend(lo, hi, q.g);
        return {value, lo_idx, hi_idx, q.g};
    }

    /// The adjoint of `quantile`: adds `(1 - weight) * qbar` to `xbar[lo]` and `weight * qbar` to `xbar[hi]`.
    /// Throws `vx::Error` `array.size_mismatch` when `xbar.size() != x.size()`. For the NaN cases it adds nothing.
    inline void quantile_adjoint(std::span<const double> x, double p, double qbar, std::span<double> xbar) {
        if (xbar.size() != x.size()) {
            vx::errors::throw_size_mismatch("vx::math::quantile_adjoint", x.size(), xbar.size());
        }
        const std::size_t n = x.size();
        if (n == 0 || !detail::valid_probability(p) || detail::any_nan(x)) {
            return;
        }
        const QuantilePick pick = quantile_pick(x, p);
        xbar[pick.lo] += (1.0 - pick.weight) * qbar;
        xbar[pick.hi] += pick.weight * qbar;
    }

} // namespace math
VX_TARGET_END
