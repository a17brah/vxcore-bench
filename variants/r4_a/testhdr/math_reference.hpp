#pragma once

/// Reference values for the functions of math_list.hpp from the C library in long double (64-bit significand on
/// x86-64: 11 bits more than a double, enough to see errors of a few thousandths of an ULP in most places).
///
/// Where it is not enough, `reference` returns NaN and the multi-precision tables (tests/ref) are the reference:
/// the deep tail of `normal_cdf`, where the long double `erfc` error is magnified by x^2.

#include "math_list.hpp"

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace vxt {

    using LD = long double;

    constexpr LD k_sqrt2 = 1.41421356237309504880168872420969808L;
    constexpr LD k_sqrt_2pi = 2.50662827463100050241576528481104525L;

    /// exp(-x^2 / 2) with the square taken exactly (its rounding error would be multiplied by x^2 / 2).
    inline LD exp_minus_half_square(LD x) {
        const LD hi = x * x;
        const LD lo = fmal(x, x, -hi);
        return expl(-0.5L * hi) * (1.0L - 0.5L * lo);
    }
    inline LD ref_normal_pdf(LD x) { return exp_minus_half_square(x) / k_sqrt_2pi; }
    /// P(Z > z), z >= 0 or not.
    inline LD upper_tail(LD z) { return 0.5L * erfcl(z / k_sqrt2); }

    /// The quantile, by Newton's method in long double from a double starting point. `p` in (0, 1).
    inline LD ref_normal_inv(double p, double start) {
        LD z = start;
        for (int i = 0; i < 4; ++i) {
            // Solve on the side where the probability is small, so that no subtraction loses it.
            const LD f = p < 0.5 ? upper_tail(-z) - static_cast<LD>(p) : (1.0L - static_cast<LD>(p)) - upper_tail(z);
            z -= f / ref_normal_pdf(z);
        }
        return z;
    }
    inline LD ref_erfinv(double x, double start) {
        const LD ax = fabsl(static_cast<LD>(x));
        LD y = fabsl(static_cast<LD>(start));
        for (int i = 0; i < 4; ++i) {
            const LD f = ax < 0.5L ? erfl(y) - ax : (1.0L - ax) - erfcl(y);
            y -= f / (2.0L / sqrtl(3.14159265358979323846264338327950288L) * expl(-y * y));
        }
        return x < 0 ? -y : y;
    }

    /// The true value to long double accuracy, or NaN when this test has no reference for the point.
    inline LD reference(int fn, double x, double y, double got) {
        const LD v = x;
        switch (fn) {
        case vxt::fn_exp: return expl(v);
        case vxt::fn_exp2: return exp2l(v);
        case vxt::fn_expm1: return expm1l(v);
        case vxt::fn_log: return logl(v);
        case vxt::fn_log2: return log2l(v);
        case vxt::fn_log10: return log10l(v);
        case vxt::fn_log1p: return log1pl(v);
        case vxt::fn_cbrt: return cbrtl(v);
        case vxt::fn_sinh: return sinhl(v);
        case vxt::fn_cosh: return coshl(v);
        case vxt::fn_tanh: return tanhl(v);
        case vxt::fn_asinh: return asinhl(v);
        case vxt::fn_acosh: return acoshl(v);
        case vxt::fn_atanh: return atanhl(v);
        case vxt::fn_erf: return erfl(v);
        case vxt::fn_erfc: return erfcl(v);
        case vxt::fn_sin: return sinl(v);
        case vxt::fn_cos: return cosl(v);
        case vxt::fn_tan: return tanl(v);
        case vxt::fn_asin: return asinl(v);
        case vxt::fn_acos: return acosl(v);
        case vxt::fn_atan: return atanl(v);
        case vxt::fn_normal_pdf: return ref_normal_pdf(v);
        // The long double erfc loses accuracy relative to a double result as x^2 grows: the deep tail is left to the
        // multi-precision tables.
        case vxt::fn_normal_cdf: return std::fabs(x) <= 8.0 ? upper_tail(-v) : std::numeric_limits<LD>::quiet_NaN();
        case vxt::fn_normal_inv: return ref_normal_inv(x, got);
        case vxt::fn_erfinv: return ref_erfinv(x, got);
        case vxt::fn_pow: return powl(v, static_cast<LD>(y));
        default: return std::numeric_limits<LD>::quiet_NaN();
        }
    }

    /// The last place of `w`: the spacing of the doubles in the binade of `w`, the smallest subnormal below DBL_MIN.
    inline double ulp_of(double w) {
        const double aw = std::fabs(w);
        return aw < DBL_MIN ? std::numeric_limits<double>::denorm_min() : std::ldexp(1.0, std::ilogb(aw) - 52);
    }

    /// The error of `got` in units of the last place of the double nearest to `want`.
    inline double ulp_error(double got, LD want) {
        const double w = static_cast<double>(want);
        if (std::isinf(w) || std::isnan(got) || std::isinf(got)) return got == w ? 0.0 : std::numeric_limits<double>::infinity();
        return static_cast<double>(fabsl(static_cast<LD>(got) - want) / static_cast<LD>(ulp_of(w)));
    }

    /// How far apart two widths (or two targets) of one function may be, in ULPs of `want`. Every function is held to
    /// 3.5 ULP of the true value, so two implementations that are both inside the band are at most 3.5 + 3.5 = 7 ULP
    /// apart (in units of the ULP of the truth; the ULP of `want` is the same except for a result next to a power of
    /// two, where this reading is the stricter one). The kernels sit well inside the band, so this does not trip on
    /// rounding noise; a width that loses ten ULP on its own does.
    inline constexpr double k_width_ulps = 7.0;

    /// Whether two results of one function at one argument, from different widths or targets, agree as the contract
    /// requires: both NaN (the payload is not part of the contract), or the same bits (which makes the infinities and
    /// the zeros, with their signs, agree exactly), or both finite, non-zero, of one sign and at most `k_width_ulps`
    /// ULPs apart.
    inline bool consistent(double got, double want) {
        if (std::isnan(got) || std::isnan(want)) return std::isnan(got) && std::isnan(want);
        if (std::bit_cast<std::uint64_t>(got) == std::bit_cast<std::uint64_t>(want)) return true;
        if (!std::isfinite(got) || !std::isfinite(want) || got == 0.0 || want == 0.0) return false;
        if (std::signbit(got) != std::signbit(want)) return false;
        return std::fabs(got - want) <= k_width_ulps * ulp_of(want);
    }

} // namespace vxt
