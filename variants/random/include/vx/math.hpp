#pragma once

/// Elementary and special functions of a `double` or a `Batch<double>`.
///
///     vx::Batch<double> y = vx::math::exp(x);
///     double            z = vx::math::exp(1.5);
///
/// Every overload runs the same kernel (`vx/math/kernels/cores.hpp`): a `double` and a lane of a batch of any width
/// give the same accuracy band, not always the same bits (AGENTS.md, "What is reproducible"): two widths may differ by
/// a few ULP (up to 7), and the special values (NaN, infinities, signed zeros, the exact cases of C) agree exactly.
/// What always holds is that the same ABI gives the same bits on every run, and that a lane's result does not depend on
/// its neighbours. Nothing here calls the C library.
///
/// Each function has one algorithm, and some have a shorter form of it on AVX-512 where that pays on current servers
/// (selected on `BatchOps::zmm`: `vgetmantpd`/`vgetexppd` with register tables for the logarithms, `vreducepd` and
/// `vscalefpd` for exp2, register-held rows for normal_inv and erfinv, masked arithmetic for asin, acos and atan),
/// always within the same band. Accuracy and domains are measured, not promised here: see tests/vx/test_math.cpp (the
/// accuracy table of `Math.AccuracyAgainstTheCLibraryInLongDouble`), `tools/dev.sh scan` and docs/benchmarks.md.
///
/// `bivariate_normal_cdf(x, y, rho)` is Genz's method (`kernels/bivariate.hpp`); its error is absolute, 2.4e-16 at
/// most.
///
/// To run a loop over arrays at the best width the CPU has, write it as a kernel (`vx/kernel.hpp`, `VX_KERNEL`).

#include "vx/math/kernels/batch_ops.hpp"
#include "vx/math/kernels/bivariate.hpp"
#include "vx/math/kernels/cores.hpp"
#include "vx/simd/batch.hpp"

VX_TARGET_BEGIN
namespace math {

    /// The unary functions, as `X(name)`. `sqrt`, `abs`, `floor` and the other exact operations are in `vx::`.
    // clang-format off
#define VX_MATH_UNARY_FUNCTIONS(X)                                                                                     \
    X(exp) X(exp2) X(expm1) X(log) X(log2) X(log10) X(log1p) X(cbrt) X(sinh) X(cosh) X(tanh) X(asinh) X(acosh)         \
    X(atanh) X(erf) X(erfc) X(sin) X(cos) X(tan) X(asin) X(acos) X(atan) X(normal_pdf) X(normal_cdf) X(normal_inv)    \
    X(erfinv)
    // clang-format on

    namespace detail {
        using ScalarBatch = Batch<double, abi::Scalar>;
        using ScalarOps = kernels::BatchOps<abi::Scalar>;
    } // namespace detail

#define VX_MATH_DEFINE_UNARY(name)                                                                                     \
    template<class Abi>                                                                                                \
    [[nodiscard]] VX_INLINE Batch<double, Abi> name(const Batch<double, Abi>& x) noexcept {                            \
        return kernels::name##_core(kernels::BatchOps<Abi>{}, x);                                                      \
    }                                                                                                                  \
    [[nodiscard]] inline double name(double x) noexcept {                                                              \
        return kernels::name##_core(detail::ScalarOps{}, detail::ScalarBatch(x)).data;                                 \
    }
    VX_MATH_UNARY_FUNCTIONS(VX_MATH_DEFINE_UNARY)
#undef VX_MATH_DEFINE_UNARY

    /// `x^y` as `exp(y * log(x))`, for `x > 0`.
    template<class Abi>
    [[nodiscard]] VX_INLINE Batch<double, Abi> pow(const Batch<double, Abi>& x, const Batch<double, Abi>& y) noexcept {
        return kernels::pow_core(kernels::BatchOps<Abi>{}, x, y);
    }
    [[nodiscard]] inline double pow(double x, double y) noexcept {
        return kernels::pow_core(detail::ScalarOps{}, detail::ScalarBatch(x), detail::ScalarBatch(y)).data;
    }

    /// P(X <= x, Y <= y) for a standard bivariate normal (X, Y) with correlation `rho` in [-1, 1], 2.4e-16
    /// absolute at most (Genz's method, `kernels::bvn_cdf_core`). NaN for |rho| > 1 or a NaN argument; the infinities
    /// give the limits. The upper orthant P(X > x, Y > y) is `bivariate_normal_cdf(-x, -y, rho)`.
    template<class Abi>
    [[nodiscard]] VX_INLINE Batch<double, Abi> bivariate_normal_cdf(const Batch<double, Abi>& x,
                                                                    const Batch<double, Abi>& y,
                                                                    const Batch<double, Abi>& rho) noexcept {
        return kernels::bvn_cdf_core(kernels::BatchOps<Abi>{}, x, y, rho);
    }
    [[nodiscard]] inline double bivariate_normal_cdf(double x, double y, double rho) noexcept {
        return kernels::bvn_cdf_core(detail::ScalarOps{}, detail::ScalarBatch(x), detail::ScalarBatch(y),
                                     detail::ScalarBatch(rho))
            .data;
    }

} // namespace math
VX_TARGET_END
