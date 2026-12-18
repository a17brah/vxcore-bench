#pragma once

/// `Real`: a `double` or a batch of doubles. A function template over `Real` is written once and gives the same bits
/// for a plain `double` as for any lane of any batch:
///
///     template<vx::Real R>
///     R discount(R rate, R time) { return vx::fma(rate, time, R(1.0)); }
///
/// The functions a `Batch<double>` has (`min`, `fma`, `select`, ...) exist here for `double` with the same
/// definitions. They are `vx::min`, not `std::min`: `vx::min(a, b)` is `a < b ? a : b`.

#include "vx/simd/batch.hpp"

#include <concepts>

VX_TARGET_BEGIN

namespace detail {
    template<class T>
    inline constexpr bool is_double_batch_v = false;
    template<class Abi>
    inline constexpr bool is_double_batch_v<Batch<double, Abi>> = true;

    using ScalarPrims = Prims<abi::Scalar>;
} // namespace detail

template<class T>
concept Real = std::same_as<T, double> || detail::is_double_batch_v<T>;

/// The comparison result of a `Real`: `bool` for `double`, a mask for a batch.
template<Real R>
using MaskOf = decltype(R{} < R{});

/// The number of doubles a `Real` holds.
template<Real R>
inline constexpr std::size_t lanes_of = 1u;
template<class Abi>
inline constexpr std::size_t lanes_of<Batch<double, Abi>> = Batch<double, Abi>::lanes;

[[nodiscard]] VX_INLINE constexpr double min(double a, double b) noexcept { return a < b ? a : b; }
[[nodiscard]] VX_INLINE constexpr double max(double a, double b) noexcept { return a > b ? a : b; }
[[nodiscard]] VX_INLINE constexpr double abs(double a) noexcept { return detail::ScalarPrims::abs(a); }
[[nodiscard]] VX_INLINE double sqrt(double a) noexcept { return detail::ScalarPrims::sqrt(a); }
[[nodiscard]] VX_INLINE double recip_estimate(double a) noexcept { return detail::ScalarPrims::recip_estimate(a); }
[[nodiscard]] VX_INLINE double floor(double a) noexcept { return detail::ScalarPrims::floor(a); }
[[nodiscard]] VX_INLINE double ceil(double a) noexcept { return detail::ScalarPrims::ceil(a); }
[[nodiscard]] VX_INLINE double trunc(double a) noexcept { return detail::ScalarPrims::trunc(a); }
[[nodiscard]] VX_INLINE double round_even(double a) noexcept { return detail::ScalarPrims::round_even(a); }
[[nodiscard]] VX_INLINE double fma(double a, double b, double c) noexcept { return detail::ScalarPrims::fma(a, b, c); }
[[nodiscard]] VX_INLINE double fnma(double a, double b, double c) noexcept { return detail::ScalarPrims::fnma(a, b, c); }
[[nodiscard]] VX_INLINE constexpr double copysign(double magnitude, double sign) noexcept {
    return detail::ScalarPrims::bitcast_f64((detail::ScalarPrims::bitcast_i64(sign) & static_cast<std::int64_t>(0x8000000000000000ULL)) |
                                  (detail::ScalarPrims::bitcast_i64(magnitude) & 0x7FFFFFFFFFFFFFFFLL));
}
[[nodiscard]] VX_INLINE constexpr double select(bool m, double if_true, double if_false) noexcept {
    return m ? if_true : if_false;
}
[[nodiscard]] VX_INLINE constexpr bool is_nan(double a) noexcept { return a != a; }
[[nodiscard]] VX_INLINE constexpr bool all_of(bool m) noexcept { return m; }
[[nodiscard]] VX_INLINE constexpr bool any_of(bool m) noexcept { return m; }
[[nodiscard]] VX_INLINE constexpr bool none_of(bool m) noexcept { return !m; }

VX_TARGET_END
