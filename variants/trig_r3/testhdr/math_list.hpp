#pragma once

/// The functions of <vx/math.hpp>, each with the interval it is tested on: `X(name, lo, hi)`.
///
/// The interval is where the result is finite and the function is meant to be used. Outside it the tests still
/// require every width and every target to agree bit for bit (`zmm_form` functions: to `k_zmm_ulps` ULP on AVX-512, zeros,
/// infinities and NaN exactly); they do not measure accuracy there.

#include <bit>
#include <cfloat>
#include <cmath>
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

    /// The functions that have a form of their own on AVX-512 (`BatchOps::zmm`, cores.hpp): a batch of the `Avx512` ABI
    /// gives their value to `k_zmm_ulps` ULP of what a `double` or any other width gives, not the same bits (the
    /// contract is the accuracy band of the function and the special values, which agree exactly). Every other function
    /// still gives the same bits everywhere.
    inline constexpr bool zmm_form(int fn) noexcept { return fn == fn_exp2 || fn == fn_cos; }
    inline constexpr unsigned k_zmm_ulps = 7;

    /// `got` and `want` have the same bits (every NaN is the same) or, if `ulps` is not 0, are finite and nonzero with the
    /// same sign and at most `ulps` doubles apart.
    inline bool same_or_near(double got, double want, unsigned ulps) noexcept {
        if (got != got || want != want) return got != got && want != want;
        const std::uint64_t g = std::bit_cast<std::uint64_t>(got), w = std::bit_cast<std::uint64_t>(want);
        if (g == w) return true;
        if (ulps == 0 || !std::isfinite(got) || !std::isfinite(want) || got == 0.0 || want == 0.0 || ((g ^ w) >> 63) != 0)
            return false;
        return (g > w ? g - w : w - g) <= ulps;
    }

    inline constexpr MathInfo k_math[fn_count] = {
#define VXT_INFO(name, lo, hi) {#name, lo, hi, false},
            VXT_MATH_UNARY(VXT_INFO)
#undef VXT_INFO
            {"pow", 1e-6, 1e6, true},
    };

} // namespace vxt
