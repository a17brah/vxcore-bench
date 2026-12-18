#pragma once

/// The functions of <vx/math.hpp>, each with the interval it is tested on: `X(name, lo, hi)`.
///
/// The interval is where the result is finite and the function is meant to be used. Outside it the tests still
/// require every width and every target to agree bit for bit; they do not measure accuracy there.

#include <bit>
#include <cfloat>
#include <cstdint>

#define VXT_MATH_UNARY(X)                                                                                              \
    X(exp, -745.0, 709.75)                                                                                             \
    X(exp2, -1074.0, 1023.99)                                                                                          \
    X(expm1, -745.0, 709.75)                                                                                           \
    X(log, DBL_MIN, DBL_MAX)                                                                                           \
    X(log2, DBL_MIN, DBL_MAX)                                                                                          \
    X(log10, DBL_MIN, DBL_MAX)                                                                                         \
    X(log1p, -0.9999999999999999, DBL_MAX)                                                                             \
    X(cbrt, -DBL_MAX, DBL_MAX)                                                                                         \
    X(sinh, -709.75, 709.75)                                                                                           \
    X(cosh, -709.75, 709.75)                                                                                           \
    X(tanh, -DBL_MAX, DBL_MAX)                                                                                         \
    X(asinh, -DBL_MAX, DBL_MAX)                                                                                        \
    X(acosh, 1.0, DBL_MAX)                                                                                             \
    X(atanh, -0.9999999999999999, 0.9999999999999999)                                                                  \
    X(erf, -DBL_MAX, DBL_MAX)                                                                                          \
    X(erfc, -DBL_MAX, 26.5)                                                                                            \
    X(sin, -1073741824.0, 1073741824.0)                                                                                \
    X(cos, -1073741824.0, 1073741824.0)                                                                                \
    X(tan, -1073741824.0, 1073741824.0)                                                                                \
    X(asin, -1.0, 1.0)                                                                                                 \
    X(acos, -1.0, 1.0)                                                                                                 \
    X(atan, -DBL_MAX, DBL_MAX)                                                                                         \
    X(normal_pdf, -38.5, 38.5)                                                                                         \
    X(normal_cdf, -37.5, 8.25)                                                                                         \
    X(normal_inv, DBL_MIN, 0.9999999999999999)                                                                         \
    X(erfinv, -0.9999999999999999, 0.9999999999999999)

namespace vxt {

    enum MathFn : int {
#define VXT_ID(name, lo, hi) fn_##name,
        VXT_MATH_UNARY(VXT_ID)
#undef VXT_ID
        fn_pow,
        fn_count
    };

    struct MathInfo {
        const char* name;
        double lo, hi;
        bool binary;
    };

    /// `pow` is sampled with `x` in [lo, hi] and `y` in [-k_pow_y, k_pow_y], keeping the pairs whose result is finite.
    inline constexpr double k_pow_y = 60.0;

    inline constexpr MathInfo k_math[fn_count] = {
#define VXT_INFO(name, lo, hi) {#name, lo, hi, false},
            VXT_MATH_UNARY(VXT_INFO)
#undef VXT_INFO
            {"pow", 1e-6, 1e6, true},
    };

    /// The functions whose widths may differ in the last bits: `atan` on AVX-512 takes its quotient from the reciprocal
    /// estimate `vrcp14pd` (`quotient` in cores.hpp), which is within 0.53 ULP of the division and not always the same
    /// bit. The widths then agree to `k_width_ulps` ULP, and on the special values exactly. Every other function gives
    /// the same bits on every width.
    inline constexpr bool widths_may_differ(int fn) { return fn == fn_atan; }
    inline constexpr std::uint64_t k_width_ulps = 2;

    /// The same bits (any NaN equals any NaN), or finite non-zero numbers of one sign at most `n` ULP apart.
    inline bool within_ulps(double a, double b, std::uint64_t n) {
        if (a != a || b != b) return a != a && b != b;
        const auto ua = std::bit_cast<std::uint64_t>(a), ub = std::bit_cast<std::uint64_t>(b);
        if (ua == ub) return true;
        if ((ua ^ ub) >> 63 != 0 || a == 0.0 || b == 0.0 || (ua & 0x7FFFFFFFFFFFFFFFULL) >= 0x7FF0000000000000ULL ||
            (ub & 0x7FFFFFFFFFFFFFFFULL) >= 0x7FF0000000000000ULL)
            return false;
        return (ua > ub ? ua - ub : ub - ua) <= n;
    }

} // namespace vxt
