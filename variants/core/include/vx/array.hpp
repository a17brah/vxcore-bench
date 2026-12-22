#pragma once

/// Named span kernels: a function of vxcore applied to whole spans, compiled into vxcore once per target and run at the
/// best width the CPU has, whatever the flags of the file that calls it.
///
///     vx::array::exp(x, y);                  // y[i] = vx::math::exp(x[i])
///     vx::array::pow(base, expo, out);
///     vx::array::axpy(a, x, y);              // y[i] = fma(a, x[i], y[i])
///
/// Each one is `vx::map` (<vx/map.hpp>) over the batch function, so element `i` gets the bits of
/// `vx::math::name(Batch(x[i]))[0]` on the active target, whatever its position and the length of the span. The math
/// functions agree across targets within their accuracy band (see <vx/math.hpp>); the exact operations (`sqrt`, `abs`,
/// `axpy`, `scale`, `clamp`) give the same bits on every target.
///
/// Inputs come first and the output last. Every span has the size of the output, or `vx::Error`
/// `array.size_mismatch` is thrown before anything is written. An input may be the output itself; an input that
/// overlaps the output at another offset is not supported. No allocation, no threads.
///
/// The reductions (`sum`, `dot`, `variance`, `moments`, `logsumexp`, ...) add in the canonical order of <vx/fold.hpp>,
/// so their result does not depend on the width.

#include "vx/base/error.hpp"
#include "vx/fold.hpp"
#include "vx/kernel.hpp"
#include "vx/math/interp/data.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>

/// The unary span kernels, as `X(name)`: every unary function of <vx/math.hpp>, and `sqrt` and `abs`.
// clang-format off
#define VX_ARRAY_UNARY_FUNCTIONS(X)                                                                                    \
    X(exp) X(exp2) X(expm1) X(log) X(log2) X(log10) X(log1p) X(cbrt) X(sinh) X(cosh) X(tanh) X(asinh) X(acosh)        \
    X(atanh) X(erf) X(erfc) X(sin) X(cos) X(tan) X(asin) X(acos) X(atan) X(normal_pdf) X(normal_cdf) X(normal_inv)    \
    X(erfinv) X(sqrt) X(abs)
// clang-format on

namespace vx::array {

    /// The kernel objects behind the functions below (src/array.cpp). Their parameters are plain pointers and a length.
    namespace kernels {
#define VX_ARRAY_DECLARE_UNARY(name) VX_KERNEL_DECLARE(void, name, (const double* in, double* out, std::size_t n));
        VX_ARRAY_UNARY_FUNCTIONS(VX_ARRAY_DECLARE_UNARY)
#undef VX_ARRAY_DECLARE_UNARY
        VX_KERNEL_DECLARE(void, pow, (const double* base, const double* expo, double* out, std::size_t n));
        VX_KERNEL_DECLARE(void, bivariate_normal_cdf,
                          (const double* x, const double* y, const double* rho, double* out, std::size_t n));
        VX_KERNEL_DECLARE(void, normalised_implied_black_volatility,
                          (const double* beta, const double* x, const double* q, double* out, std::size_t n));
        VX_KERNEL_DECLARE(void, implied_black_volatility,
                          (const double* price, const double* forward, const double* strike, const double* t,
                           const double* q, double* out, std::size_t n));
        VX_KERNEL_DECLARE(void, interpolate,
                          (const ::vx::interpolation::CurveData& curve, const double* x, double* out, std::size_t n));
        VX_KERNEL_DECLARE(void, interpolate_with_slope,
                          (const ::vx::interpolation::CurveData& curve, const double* x, double* value, double* slope,
                           std::size_t n));
        VX_KERNEL_DECLARE(void, interpolate_adjoint,
                          (const ::vx::interpolation::CurveData& curve, const double* x, const double* fbar,
                           double* cbar, std::size_t n));
        VX_KERNEL_DECLARE(void, axpy, (double a, const double* x, double* y, std::size_t n));
        VX_KERNEL_DECLARE(void, scale, (double a, double* x, std::size_t n));
        VX_KERNEL_DECLARE(void, clamp, (const double* in, double lo, double hi, double* out, std::size_t n));

        VX_KERNEL_DECLARE(double, sum, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(double, dot, (const double* a, const double* b, std::size_t n));
        VX_KERNEL_DECLARE(double, sum_squares, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(double, sum_squared_deviations, (const double* x, double c, std::size_t n));
        VX_KERNEL_DECLARE(double, sum_cross_deviations,
                          (const double* x, double cx, const double* y, double cy, std::size_t n));
        VX_KERNEL_DECLARE(::vx::Moments, moments, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(double, sum_compensated, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(double, dot_compensated, (const double* a, const double* b, std::size_t n));
        VX_KERNEL_DECLARE(std::size_t, argmin, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(std::size_t, argmax, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(void, cumsum, (const double* in, double* out, std::size_t n));
        VX_KERNEL_DECLARE(double, logsumexp, (const double* x, std::size_t n));
        VX_KERNEL_DECLARE(void, softmax, (const double* in, double* out, std::size_t n));
    } // namespace kernels

    namespace detail {
        inline void check_size(const char* function, std::size_t expected, std::size_t got) {
            if (got != expected) {
                errors::throw_size_mismatch(function, expected, got);
            }
        }
        /// Refuses plain curve data that no curve makes (the kernels have a body for degrees 0, 1 and 3 only).
        inline void check_curve(const char* function, const interpolation::CurveData& c) {
            const bool known_axis =
                c.axis.kind == interpolation::AxisKind::uniform || c.axis.kind == interpolation::AxisKind::sorted;
            if (!known_axis || !(c.degree == 0 || c.degree == 1 || c.degree == 3) || c.axis.n == 0) {
                errors::throw_invalid(function, "the curve data must have a uniform or sorted axis of at least one "
                                                "knot and degree 0, 1 or 3");
            }
        }
    } // namespace detail

    /// `out[i] = vx::math::name(in[i])` (`vx::sqrt`, `vx::abs` for those two).
#define VX_ARRAY_DEFINE_UNARY(name)                                                                                    \
    inline void name(std::span<const double> in, std::span<double> out) {                                              \
        detail::check_size("vx::array::" #name, out.size(), in.size());                                                \
        kernels::name(in.data(), out.data(), out.size());                                                              \
    }
    VX_ARRAY_UNARY_FUNCTIONS(VX_ARRAY_DEFINE_UNARY)
#undef VX_ARRAY_DEFINE_UNARY

    /// `out[i] = vx::math::pow(base[i], expo[i])`.
    inline void pow(std::span<const double> base, std::span<const double> expo, std::span<double> out) {
        detail::check_size("vx::array::pow", out.size(), base.size());
        detail::check_size("vx::array::pow", out.size(), expo.size());
        kernels::pow(base.data(), expo.data(), out.data(), out.size());
    }

    /// `out[i] = vx::math::bivariate_normal_cdf(x[i], y[i], rho[i])`.
    inline void bivariate_normal_cdf(std::span<const double> x, std::span<const double> y, std::span<const double> rho,
                                     std::span<double> out) {
        detail::check_size("vx::array::bivariate_normal_cdf", out.size(), x.size());
        detail::check_size("vx::array::bivariate_normal_cdf", out.size(), y.size());
        detail::check_size("vx::array::bivariate_normal_cdf", out.size(), rho.size());
        kernels::bivariate_normal_cdf(x.data(), y.data(), rho.data(), out.data(), out.size());
    }

    /// `out[i] = vx::math::normalised_implied_black_volatility(beta[i], x[i], q[i])`, with the bits of that call on the
    /// active target. The elements are solved in chunks: each is classified by the branch of Let's Be Rational it
    /// takes, the chunk is sorted by branch, and every branch runs as whole batches through its own entry point, so a
    /// batch never pays for a branch none of its lanes needs (see `vx::math::detail::lbr_solve_branch`).
    inline void normalised_implied_black_volatility(std::span<const double> beta, std::span<const double> x,
                                                    std::span<const double> q, std::span<double> out) {
        detail::check_size("vx::array::normalised_implied_black_volatility", out.size(), beta.size());
        detail::check_size("vx::array::normalised_implied_black_volatility", out.size(), x.size());
        detail::check_size("vx::array::normalised_implied_black_volatility", out.size(), q.size());
        kernels::normalised_implied_black_volatility(beta.data(), x.data(), q.data(), out.data(), out.size());
    }

    /// `out[i] = vx::math::implied_black_volatility(price[i], forward[i], strike[i], t[i], q[i])`, with the bits of
    /// that call on the active target, solved by branch as `normalised_implied_black_volatility`.
    inline void implied_black_volatility(std::span<const double> price, std::span<const double> forward,
                                         std::span<const double> strike, std::span<const double> t,
                                         std::span<const double> q, std::span<double> out) {
        detail::check_size("vx::array::implied_black_volatility", out.size(), price.size());
        detail::check_size("vx::array::implied_black_volatility", out.size(), forward.size());
        detail::check_size("vx::array::implied_black_volatility", out.size(), strike.size());
        detail::check_size("vx::array::implied_black_volatility", out.size(), t.size());
        detail::check_size("vx::array::implied_black_volatility", out.size(), q.size());
        kernels::implied_black_volatility(price.data(), forward.data(), strike.data(), t.data(), q.data(), out.data(),
                                          out.size());
    }

    // Interpolation (<vx/math/interp.hpp>): a curve is passed as its plain data (`curve.data()`, valid while the curve
    // lives), and the kernel of the active target evaluates it at the best width the CPU has. Each element is the call
    // of the curve on one `double` (`curve.view()(x[i])`), bit for bit, whatever its position and the width.

    /// `out[i] = curve(x[i])`.
    inline void interpolate(const interpolation::CurveData& curve, std::span<const double> x, std::span<double> out) {
        detail::check_curve("vx::array::interpolate", curve);
        detail::check_size("vx::array::interpolate", out.size(), x.size());
        kernels::interpolate(curve, x.data(), out.data(), out.size());
    }

    /// `value[i] = curve(x[i])` and `slope[i] = d curve / dx` at `x[i]`.
    inline void interpolate_with_slope(const interpolation::CurveData& curve, std::span<const double> x,
                                       std::span<double> value, std::span<double> slope) {
        detail::check_curve("vx::array::interpolate_with_slope", curve);
        detail::check_size("vx::array::interpolate_with_slope", value.size(), x.size());
        detail::check_size("vx::array::interpolate_with_slope", value.size(), slope.size());
        kernels::interpolate_with_slope(curve, x.data(), value.data(), slope.data(), value.size());
    }

    /// Stage 1 of the adjoint of the curve in its data, for the queries `x[i]` with output adjoints `fbar[i]`: adds the
    /// weights to `node_adjoint`, the `(n + 1) * (degree + 1)` numbers of a `NodeAdjoint` (`NodeAdjoint::values()`), in
    /// the order of the queries, so the result has the bits of one `CurveView::adjoint` call after another. Stage 2 is
    /// `Fit::adjoint`.
    inline void interpolate_adjoint(const interpolation::CurveData& curve, std::span<const double> x,
                                    std::span<const double> fbar, std::span<double> node_adjoint) {
        detail::check_curve("vx::array::interpolate_adjoint", curve);
        detail::check_size("vx::array::interpolate_adjoint", x.size(), fbar.size());
        detail::check_size("vx::array::interpolate_adjoint",
                           (curve.axis.n + 1) * (static_cast<std::size_t>(curve.degree) + 1), node_adjoint.size());
        kernels::interpolate_adjoint(curve, x.data(), fbar.data(), node_adjoint.data(), x.size());
    }

    /// The same for anything that has `data()` returning the plain data: a `Curve`.
    template<class C>
        requires requires(const C& c) {
            { c.data() } -> std::same_as<interpolation::CurveData>;
        }
    inline void interpolate(const C& curve, std::span<const double> x, std::span<double> out) {
        interpolate(curve.data(), x, out);
    }
    template<class C>
        requires requires(const C& c) {
            { c.data() } -> std::same_as<interpolation::CurveData>;
        }
    inline void interpolate_with_slope(const C& curve, std::span<const double> x, std::span<double> value,
                                       std::span<double> slope) {
        interpolate_with_slope(curve.data(), x, value, slope);
    }
    template<class C>
        requires requires(const C& c) {
            { c.data() } -> std::same_as<interpolation::CurveData>;
        }
    inline void interpolate_adjoint(const C& curve, std::span<const double> x, std::span<const double> fbar,
                                    std::span<double> node_adjoint) {
        interpolate_adjoint(curve.data(), x, fbar, node_adjoint);
    }

    /// `y[i] = fma(a, x[i], y[i])`: one rounding, the same bits on every target.
    inline void axpy(double a, std::span<const double> x, std::span<double> y) {
        detail::check_size("vx::array::axpy", y.size(), x.size());
        kernels::axpy(a, x.data(), y.data(), y.size());
    }

    /// `x[i] = a * x[i]`.
    inline void scale(std::span<double> x, double a) { kernels::scale(a, x.data(), x.size()); }

    /// `out[i] = min(hi, max(lo, in[i]))` with x86 `min`/`max`: `in[i]` when it lies in [lo, hi] (signed zeros kept, as
    /// `std::clamp`), and NaN stays NaN. Needs `lo <= hi`.
    inline void clamp(std::span<const double> in, double lo, double hi, std::span<double> out) {
        detail::check_size("vx::array::clamp", out.size(), in.size());
        kernels::clamp(in.data(), lo, hi, out.data(), out.size());
    }

    // Reductions. Every sum is the canonical fold of <vx/fold.hpp>: the same bits on every target and at every width
    // for exact terms (sum, dot, sum of squares, deviations), within the band of `exp` for logsumexp and softmax.

    /// The canonical sum of `x`, `vx::fold::sum(x)`; 0 for an empty span.
    [[nodiscard]] inline double sum(std::span<const double> x) { return kernels::sum(x.data(), x.size()); }

    /// The canonical sum of the products `a[i] * b[i]`, each rounded (no fused multiply-add, so the fold is the one of
    /// `sum`).
    [[nodiscard]] inline double dot(std::span<const double> a, std::span<const double> b) {
        detail::check_size("vx::array::dot", a.size(), b.size());
        return kernels::dot(a.data(), b.data(), a.size());
    }

    /// The canonical sum of `x[i] * x[i]`.
    [[nodiscard]] inline double sum_squares(std::span<const double> x) {
        return kernels::sum_squares(x.data(), x.size());
    }

    /// `sum(x) / n`; NaN for an empty span.
    [[nodiscard]] inline double mean(std::span<const double> x) { return sum(x) / static_cast<double>(x.size()); }

    /// The variance with `n - ddof` in the denominator: `ddof` 0 is the population variance, 1 the sample variance
    /// (Bessel). Two passes: the mean, then the canonical sum of `(x[i] - mean)^2`. NaN when `n <= ddof`.
    [[nodiscard]] inline double variance(std::span<const double> x, std::size_t ddof) {
        const std::size_t n = x.size();
        if (n <= ddof) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double m = mean(x);
        return kernels::sum_squared_deviations(x.data(), m, n) / static_cast<double>(n - ddof);
    }

    /// `sqrt(variance(x, ddof))`.
    [[nodiscard]] inline double stddev(std::span<const double> x, std::size_t ddof) {
        return std::sqrt(variance(x, ddof));
    }

    /// The covariance of `x` and `y` with `n - ddof` in the denominator: two passes, as `variance`. NaN when
    /// `n <= ddof`.
    [[nodiscard]] inline double covariance(std::span<const double> x, std::span<const double> y, std::size_t ddof) {
        detail::check_size("vx::array::covariance", x.size(), y.size());
        const std::size_t n = x.size();
        if (n <= ddof) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double mx = mean(x), my = mean(y);
        return kernels::sum_cross_deviations(x.data(), mx, y.data(), my, n) / static_cast<double>(n - ddof);
    }

    /// Pearson's correlation of `x` and `y`, clamped to [-1, 1]. NaN when a series is constant or empty.
    [[nodiscard]] inline double correlation(std::span<const double> x, std::span<const double> y) {
        detail::check_size("vx::array::correlation", x.size(), y.size());
        const std::size_t n = x.size();
        const double mx = mean(x), my = mean(y);
        const double sxy = kernels::sum_cross_deviations(x.data(), mx, y.data(), my, n);
        const double sxx = kernels::sum_squared_deviations(x.data(), mx, n);
        const double syy = kernels::sum_squared_deviations(y.data(), my, n);
        const double r = sxy / std::sqrt(sxx * syy); // one rounding fewer than sqrt(sxx) * sqrt(syy): 1 for x == y
        return r != r ? r : std::min(1.0, std::max(-1.0, r));
    }

    /// The canonical moments of `x` (`vx::fold::moments`): count, mean and second central moment in one pass, with
    /// Vector's bits. `variance(x, ddof)` is the two-pass form.
    [[nodiscard]] inline Moments moments(std::span<const double> x) { return kernels::moments(x.data(), x.size()); }

    /// `sqrt(sum_squares(x))`. It overflows when the squares do.
    [[nodiscard]] inline double norm2(std::span<const double> x) { return std::sqrt(sum_squares(x)); }

    /// `sqrt(sum_squares(x) / n)`; NaN for an empty span.
    [[nodiscard]] inline double rms(std::span<const double> x) {
        return std::sqrt(sum_squares(x) / static_cast<double>(x.size()));
    }

    /// A compensated sum (Neumaier): 16 stripes, element `i` going to stripe `i % 16`, each a running sum and its
    /// correction; then the 16 sums and the 16 corrections, in stripe order, go through one more Neumaier sum. The
    /// error stays near one rounding of the result for any length, where `sum`'s grows with it. The same bits on every
    /// target (the stripes do not depend on the width), but not those of `sum`.
    [[nodiscard]] inline double sum_compensated(std::span<const double> x) {
        return kernels::sum_compensated(x.data(), x.size());
    }

    /// The compensated dot product: `sum_compensated` of the products, with the rounding error of every product
    /// (`fma(a, b, -a * b)`) added to its stripe's correction (Ogita, Rump and Oishi's Dot2).
    [[nodiscard]] inline double dot_compensated(std::span<const double> a, std::span<const double> b) {
        detail::check_size("vx::array::dot_compensated", a.size(), b.size());
        return kernels::dot_compensated(a.data(), b.data(), a.size());
    }

    /// The index of the first smallest element; a NaN counts as smaller than any number (the first NaN wins, as in
    /// NumPy), and -0 equals +0. Throws `vx::Error` `array.empty` for an empty span.
    [[nodiscard]] inline std::size_t argmin(std::span<const double> x) {
        if (x.empty()) {
            errors::throw_empty("vx::array::argmin");
        }
        return kernels::argmin(x.data(), x.size());
    }

    /// The index of the first largest element; a NaN counts as larger than any number (the first NaN wins).
    /// Throws `vx::Error` `array.empty` for an empty span.
    [[nodiscard]] inline std::size_t argmax(std::span<const double> x) {
        if (x.empty()) {
            errors::throw_empty("vx::array::argmax");
        }
        return kernels::argmax(x.data(), x.size());
    }

    /// `x[argmin(x)]`: NaN if any element is NaN, and the first of tied zeros.
    [[nodiscard]] inline double minimum(std::span<const double> x) { return x[argmin(x)]; }

    /// `x[argmax(x)]`: NaN if any element is NaN, and the first of tied zeros.
    [[nodiscard]] inline double maximum(std::span<const double> x) { return x[argmax(x)]; }

    /// `out[i] = in[0] + ... + in[i]`, added one after the other (the plain loop's bits).
    inline void cumsum(std::span<const double> in, std::span<double> out) {
        detail::check_size("vx::array::cumsum", out.size(), in.size());
        kernels::cumsum(in.data(), out.data(), out.size());
    }

    /// `log(sum exp(x[i]))`, as `m + log(sum exp(x[i] - m))` with `m = maximum(x)` so that nothing overflows; the sum
    /// is canonical. `m` itself when it is NaN or infinite; -inf for an empty span.
    [[nodiscard]] inline double logsumexp(std::span<const double> x) { return kernels::logsumexp(x.data(), x.size()); }

    /// `out[i] = exp(in[i] - m) / z`, with `m = maximum(in)` and `z` the canonical sum of the exponentials; the
    /// division is a product by `1 / z`. The outputs sum to 1 within a few roundings.
    inline void softmax(std::span<const double> in, std::span<double> out) {
        detail::check_size("vx::array::softmax", out.size(), in.size());
        kernels::softmax(in.data(), out.data(), out.size());
    }

} // namespace vx::array
