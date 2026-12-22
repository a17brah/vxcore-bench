#pragma once

/// The slope rules of the cubic Hermite curves (<vx/math/interp/cubic.hpp>): from knots x and values y to a slope d_i
/// (per unit of x) at every knot, with the exact Jacobian of what is computed.
///
/// Every cubic scheme of brick 3.4b is a cubic Hermite curve through (x_i, y_i) with slopes d_i; the schemes differ
/// only in the rule that makes the slopes (docs/interpolation_design.md section 3.3). A rule is a small value type:
///
///     rule.slopes(x, y, d);                          // the slopes, nothing else (the plain path)
///     rule.slopes_adjoint(x, y, dbar, ybar);         // ybar += J_d^T dbar, J_d = dd/dy at y
///     rule.slopes_tangent(x, y, dy, dd);             // dd = J_d dy
///     auto state = rule.fit_slopes(x, y, d);         // the slopes, and what the two maps need, kept
///     state.adjoint(dbar, ybar, pbar);               // the same maps from the kept state: no refit, no solve
///     state.tangent(dy, dp, dd);                     //   beyond one O(n) back-substitution
///
/// `pbar` and `dp` are the adjoints and perturbations of the rule's own data (`ClampedSpline`'s two end slopes;
/// `Rule::parameters` of them, none for the other rules); an empty span leaves them out.
///
/// **Two paths, one formula.** Each rule's formula is written once, as a template over its number type: `double` for
/// the plain path (`slopes`, and `fit_cubic` until a derivative is asked for), `detail::Lin` (a value and its
/// gradient) for the path that keeps the Jacobian (`fit_slopes`). The value of a `Lin` is computed by exactly the
/// operations of the `double` path and every branch tests the values, so both paths give the same slopes to the bit
/// (tests/vx/test_interp_slopes.cpp). A spline's state takes its slopes from the plain solve and adds the Jacobian.
///
/// **J is the derivative of the computed branch.** For the splines and the Bessel and secant-mean slopes, J depends on
/// the knots only. The limited rules (Hyman, PCHIP, Akima, Fritsch-Butland, Kruger, harmonic) choose a branch from the
/// data (a zero slope, a clipped slope, an end formula); J is the exact Jacobian of the branch taken at y, formed while
/// the slopes are computed (forward mode over the five values y_{i-2} .. y_{i+2} that a slope can depend on). At a
/// switching point (a tie between two candidates, a zero secant, an equality that selects a formula) the function has
/// a kink and J is the derivative of the branch the comparison chose, as the comparison is written in the rule (stated
/// with each rule). Away from such points J matches central differences of the slopes
/// (tests/vx/test_interp_slopes.cpp).
///
/// Domain: `x` strictly increasing and finite (an axis's knots), n >= 1, `y` and `d` of n elements. Every rule accepts
/// n = 1 (slope 0, or the clamped value) and n = 2 (the secant, or the clamped values); the small cases of each rule
/// are stated with it. Errors: `array.empty` for n = 0, `array.size_mismatch` for spans of the wrong length,
/// `argument.invalid` for knots that are not strictly increasing and finite, or periodic data with y_0 != y_{n-1}.
///
/// The arithmetic of each rule is that of the library it names (SciPy 1.18 `scipy/interpolate/_cubic.py`, QuantLib 1.33
/// `ql/math/interpolations/cubicinterpolation.hpp`, Vector's `monotone_cubic.hpp`), operation for operation where it
/// is stated; the solves differ (an LU without pivoting here), so a spline agrees with SciPy to a few ulp, not bit for
/// bit. This is fit-time code on doubles, compiled per target like the rest. A limited rule computes both sides of a
/// data-dependent choice and then selects one (the value of the side not taken is discarded), so that the plain loop
/// over the knots has no branch and the compiler can vectorize it; the result is that of the comparison as written.

#include "vx/base/error.hpp"
#include "vx/math/tridiagonal.hpp"
#include "vx/simd/real.hpp"

#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math::interp {

    namespace detail {

        /// The number of values a local slope may depend on: y_{c-2} .. y_{c+2} around its knot c.
        inline constexpr std::size_t k_stencil = 5;

        /// A number and its gradient in the five values around a knot: forward mode over the stencil. The value is
        /// computed by exactly the operations written (the same bits as the plain formula on doubles); the gradient
        /// is the derivative of those operations (a division scales the gradient by the reciprocal, one rounding
        /// more than a division, which a Jacobian does not mind).
        struct Lin {
            double v = 0.0;
            double g[k_stencil] = {};
        };

        VX_INLINE Lin operator+(const Lin& a, const Lin& b) noexcept {
            Lin r;
            r.v = a.v + b.v;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = a.g[j] + b.g[j];
            }
            return r;
        }
        VX_INLINE Lin operator-(const Lin& a, const Lin& b) noexcept {
            Lin r;
            r.v = a.v - b.v;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = a.g[j] - b.g[j];
            }
            return r;
        }
        VX_INLINE Lin operator-(const Lin& a) noexcept {
            Lin r;
            r.v = -a.v;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = -a.g[j];
            }
            return r;
        }
        VX_INLINE Lin operator*(double c, const Lin& a) noexcept {
            Lin r;
            r.v = c * a.v;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = c * a.g[j];
            }
            return r;
        }
        VX_INLINE Lin operator*(const Lin& a, double c) noexcept { return c * a; }
        VX_INLINE Lin operator*(const Lin& a, const Lin& b) noexcept {
            Lin r;
            r.v = a.v * b.v;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = a.g[j] * b.v + b.g[j] * a.v;
            }
            return r;
        }
        VX_INLINE Lin operator/(const Lin& a, double c) noexcept {
            Lin r;
            r.v = a.v / c;
            const double inv = 1.0 / c;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = a.g[j] * inv;
            }
            return r;
        }
        VX_INLINE Lin operator/(const Lin& a, const Lin& b) noexcept {
            Lin r;
            r.v = a.v / b.v;
            const double inv = 1.0 / b.v;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = (a.g[j] - r.v * b.g[j]) * inv;
            }
            return r;
        }
        VX_INLINE Lin operator/(double c, const Lin& b) noexcept {
            Lin r;
            r.v = c / b.v;
            // d(c / b) = -(c / b)^2 / c: no second division by b, and none at all for the constants 1 and 2.
            const double f = c == 0.0 ? 0.0 : -(r.v * r.v) / c;
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = f * b.g[j];
            }
            return r;
        }

        // The operations a rule needs beyond arithmetic, the same on both number types: the value, |a|, min, max, a
        // selection and a constant. Each tests the value only, so both types take the same branch.

        [[nodiscard]] inline double value_of(double a) noexcept { return a; }
        [[nodiscard]] inline double value_of(const Lin& a) noexcept { return a.v; }
        /// `c ? a : b`, both computed. On doubles it is a bit mask, not a conditional: GCC would otherwise sink the
        /// computation of a side into a branch, and then not vectorize the loop (it does not speculate a division
        /// under -ftrapping-math).
        [[nodiscard]] inline double pick(bool c, double a, double b) noexcept {
            const std::uint64_t m = std::uint64_t{0} - static_cast<std::uint64_t>(c);
            return std::bit_cast<double>((std::bit_cast<std::uint64_t>(a) & m) |
                                         (std::bit_cast<std::uint64_t>(b) & ~m));
        }
        // On `Lin` too a selection is a blend, not a branch: the data decides it, and a mispredicted branch costs more
        // than the six blends.
        [[nodiscard]] VX_INLINE Lin pick(bool c, const Lin& a, const Lin& b) noexcept {
            Lin r;
            r.v = pick(c, a.v, b.v);
            for (std::size_t j = 0; j < k_stencil; ++j) {
                r.g[j] = pick(c, a.g[j], b.g[j]);
            }
            return r;
        }
        /// |a|, written as a comparison (at a = -0 it gives -0, as the `Lin` form does); at the kink a = 0 the
        /// derivative of the side a >= 0.
        [[nodiscard]] inline double abs_of(double a) noexcept { return a < 0.0 ? -a : a; }
        [[nodiscard]] VX_INLINE Lin abs_of(const Lin& a) noexcept { return pick(a.v < 0.0, -a, a); }
        /// `std::min(a, b)`: `a` unless `b < a` (a tie takes `a`, and its gradient).
        [[nodiscard]] inline double min_of(double a, double b) noexcept { return b < a ? b : a; }
        [[nodiscard]] VX_INLINE Lin min_of(const Lin& a, const Lin& b) noexcept { return pick(b.v < a.v, b, a); }
        /// `std::max(a, b)`: `a` unless `a < b`.
        [[nodiscard]] inline double max_of(double a, double b) noexcept { return a < b ? b : a; }
        [[nodiscard]] VX_INLINE Lin max_of(const Lin& a, const Lin& b) noexcept { return pick(a.v < b.v, b, a); }
        /// The constant c (no gradient).
        template<class T>
        [[nodiscard]] T constant(double c) noexcept {
            if constexpr (std::is_same_v<T, double>) {
                return c;
            } else {
                Lin r;
                r.v = c;
                return r;
            }
        }

        /// `numpy.sign(a) != numpy.sign(b)` (a NaN has sign 0 here; the data has none), written with comparisons only
        /// (it vectorizes).
        inline bool signs_differ(double a, double b) noexcept {
            return ((a > 0.0) != (b > 0.0)) | ((a < 0.0) != (b < 0.0));
        }

        /// The knots, the values and their secants seen from a knot, in the number type of a path.
        template<class T>
        class Stencil;

        /// The plain path's view: the secants `S_k = (y_{k+1} - y_k) / h_k` are computed once (`fill_secants`).
        template<>
        class Stencil<double> {
          public:
            /// `inv_secants` (if given): the reciprocals `1 / S_k`, for a rule that reads them (`inv_secant`).
            Stencil(const double* x, const double* y, const double* secants,
                    const double* inv_secants = nullptr) noexcept
                : x_(x), y_(y), s_(secants), r_(inv_secants) {}

            [[nodiscard]] double x(std::size_t k) const noexcept { return x_[k]; }
            [[nodiscard]] double y(std::size_t k) const noexcept { return y_[k]; }
            /// The width of interval k, `x_{k+1} - x_k`.
            [[nodiscard]] double h(std::size_t k) const noexcept { return x_[k + 1] - x_[k]; }
            /// The secant of interval k (SciPy's `np.diff(y) / dx`, QuantLib's `S_`).
            [[nodiscard]] double secant(std::size_t k) const noexcept { return s_[k]; }
            /// `1 / S_k`, computed once per interval and read by the two knots beside it.
            [[nodiscard]] double inv_secant(std::size_t k) const noexcept {
                assert(r_ != nullptr);
                return r_[k];
            }

          private:
            const double* x_;
            const double* y_;
            const double* s_;
            const double* r_;
        };

        /// The state path's view from knot c: the values as `Lin` with their gradient in the stencil of c. A secant
        /// is the value of `fill_secants` with the gradient `(-1, 1) / h_k` (`inv_h` holds `1 / h_k`).
        template<>
        class Stencil<Lin> {
          public:
            Stencil(const double* x, const double* y, const double* secants, const double* inv_h,
                    std::size_t c) noexcept
                : x_(x), y_(y), s_(secants), inv_h_(inv_h), c_(static_cast<std::ptrdiff_t>(c)) {}

            [[nodiscard]] double x(std::size_t k) const noexcept { return x_[k]; }
            // The gradients are written by comparison, not at a computed index: a store at a variable offset followed
            // by a wide load of the gradient defeats store forwarding.
            [[nodiscard]] VX_INLINE Lin y(std::size_t k) const noexcept {
                Lin r;
                r.v = y_[k];
                const std::size_t j = slot(k);
                for (std::size_t l = 0; l < k_stencil; ++l) {
                    r.g[l] = l == j ? 1.0 : 0.0;
                }
                return r;
            }
            [[nodiscard]] double h(std::size_t k) const noexcept { return x_[k + 1] - x_[k]; }
            /// `1 / S_k`: the value of the plain path's reciprocal.
            [[nodiscard]] VX_INLINE Lin inv_secant(std::size_t k) const noexcept { return 1.0 / secant(k); }
            [[nodiscard]] VX_INLINE Lin secant(std::size_t k) const noexcept {
                Lin r;
                r.v = s_[k];
                const std::size_t j = slot(k);
                assert(j + 1 < k_stencil);
                const double w = inv_h_[k];
                for (std::size_t l = 0; l < k_stencil; ++l) {
                    r.g[l] = l == j ? -w : (l == j + 1 ? w : 0.0);
                }
                return r;
            }

          private:
            [[nodiscard]] std::size_t slot(std::size_t k) const noexcept {
                const std::ptrdiff_t j = static_cast<std::ptrdiff_t>(k) - c_ + 2;
                assert(j >= 0 && j < static_cast<std::ptrdiff_t>(k_stencil));
                return static_cast<std::size_t>(j);
            }

            const double* x_;
            const double* y_;
            const double* s_;
            const double* inv_h_;
            std::ptrdiff_t c_;
        };

        /// The secant of interval k, `(y[k+1] - y[k]) / (x[k+1] - x[k])`: the one place it is written.
        [[nodiscard]] VX_INLINE double secant_at(const double* x, const double* y, std::size_t k) noexcept {
            return (y[k + 1] - y[k]) / (x[k + 1] - x[k]);
        }

        /// The secants of the n - 1 intervals.
        inline void fill_secants(const double* __restrict x, const double* __restrict y, double* __restrict s,
                                 std::size_t n) noexcept {
            for (std::size_t k = 0; k + 1 < n; ++k) {
                s[k] = secant_at(x, y, k);
            }
        }

        /// The plain view of `Stencil<double>` that computes each secant where it is read (a spline's solve is bound
        /// by the latency of its recurrence, so the divisions cost nothing there, and no array is filled).
        class SecantStencil {
          public:
            SecantStencil(const double* x, const double* y) noexcept : x_(x), y_(y) {}

            [[nodiscard]] double x(std::size_t k) const noexcept { return x_[k]; }
            [[nodiscard]] double y(std::size_t k) const noexcept { return y_[k]; }
            [[nodiscard]] double h(std::size_t k) const noexcept { return x_[k + 1] - x_[k]; }
            [[nodiscard]] double secant(std::size_t k) const noexcept { return secant_at(x_, y_, k); }

          private:
            const double* x_;
            const double* y_;
        };

        /// The plumbing of the slope rules, private to each rule (which names this struct its friend): the plain
        /// path without checks or allocation `slopes_from_secants(x, y, secants, work, d)` (`secants` holds the n - 1
        /// secants `(y_{k+1} - y_k) / (x_{k+1} - x_k)`, from `fill_secants`, unless the rule has
        /// `k_computes_secants`; `work` at least 2 n doubles), a local rule's formula `slope(s, i, n)` and
        /// `interior(s, i)` (and `k_reciprocal_secants`: it reads `1 / S_k`), a filter's verdicts `limit(s, i, n, t)`
        /// and `interior(s, i, t)`, and the name a rule's errors carry, `k_name`.
        struct RuleAccess {
            template<class R>
            static constexpr bool reads_secants() noexcept {
                return !requires { R::k_computes_secants; };
            }
            template<class R>
            static constexpr bool reciprocal_secants() noexcept {
                return requires { R::k_reciprocal_secants; };
            }
            template<class R>
            static constexpr const char* name() noexcept {
                return R::k_name;
            }
            template<class R>
            static void slopes_from_secants(const R& rule, std::span<const double> x, std::span<const double> y,
                                            std::span<const double> secants, std::span<double> work,
                                            std::span<double> d) {
                rule.slopes_from_secants(x, y, secants, work, d);
            }
            template<class R, class S>
            VX_INLINE static auto slope(const R& rule, const S& s, std::size_t i, std::size_t n) noexcept {
                return rule.slope(s, i, n);
            }
            template<class R, class S>
            VX_INLINE static auto interior(const R& rule, const S& s, std::size_t i) noexcept {
                return rule.interior(s, i);
            }
            template<class Filter, class S>
            VX_INLINE static auto limit(const S& s, std::size_t i, std::size_t n, double t) noexcept {
                return Filter::limit(s, i, n, t);
            }
            /// The interior loop of `filter_plain`, here so that it calls the filter's verdict directly: GCC does not
            /// vectorize it through a forwarding function (2.5 times slower at n = 1024).
            template<class Filter>
            static void filter_interior(const double* x, const double* y, const double* secants, double* d,
                                        std::size_t lo, std::size_t hi) noexcept;
        };

        /// Whether a rule's `slopes_from_secants` reads its `secants` argument (the splines compute theirs).
        template<class R>
        inline constexpr bool reads_secants = RuleAccess::reads_secants<R>();

        /// What the state path reads besides x and y: the secants and the reciprocal widths.
        class LinData {
          public:
            LinData(std::span<const double> x, std::span<const double> y)
                : x_(x.data()), y_(y.data()), n_(x.size()), s_(n_ > 1 ? 2 * (n_ - 1) : 0) {
                fill_secants(x_, y_, s_.data(), n_);
                for (std::size_t k = 0; k + 1 < n_; ++k) {
                    s_[n_ - 1 + k] = 1.0 / (x_[k + 1] - x_[k]);
                }
            }
            [[nodiscard]] Stencil<Lin> at(std::size_t c) const noexcept {
                return Stencil<Lin>(x_, y_, s_.data(), s_.data() + (n_ > 1 ? n_ - 1 : 0), c);
            }
            [[nodiscard]] Stencil<double> plain() const noexcept { return Stencil<double>(x_, y_, s_.data()); }
            [[nodiscard]] std::span<const double> secants() const noexcept { return {s_.data(), n_ > 1 ? n_ - 1 : 0}; }

          private:
            const double* x_;
            const double* y_;
            std::size_t n_;
            std::vector<double> s_;
        };

        /// One row of the stencil form per knot: row i holds the derivatives of a quantity of knot i in y_{i-2} ..
        /// y_{i+2} (entries outside 0 .. n - 1 are zero).
        class StencilRows {
          public:
            StencilRows() = default;
            StencilRows(std::size_t rows, std::size_t n) : n_(n), w_(rows * k_stencil, 0.0) {}

            [[nodiscard]] std::size_t rows() const noexcept { return w_.size() / k_stencil; }
            void set(std::size_t i, const Lin& v) noexcept {
                for (std::size_t j = 0; j < k_stencil; ++j) {
                    w_[i * k_stencil + j] = v.g[j];
                }
            }
            void clear(std::size_t i) noexcept {
                for (std::size_t j = 0; j < k_stencil; ++j) {
                    w_[i * k_stencil + j] = 0.0;
                }
            }
            /// Row i times `dy`.
            [[nodiscard]] double dot(std::size_t i, std::span<const double> dy) const noexcept {
                double s = 0.0;
                for (std::size_t j = 0; j < k_stencil; ++j) {
                    const std::size_t k = i + j;
                    if (k >= 2 && k - 2 < n_) {
                        s += w_[i * k_stencil + j] * dy[k - 2];
                    }
                }
                return s;
            }
            /// `ybar += rows^T bar`, row by row.
            void add_transpose(std::span<const double> bar, std::span<double> ybar) const noexcept {
                const std::size_t m = rows();
                for (std::size_t i = 0; i < m; ++i) {
                    for (std::size_t j = 0; j < k_stencil; ++j) {
                        const std::size_t k = i + j;
                        if (k >= 2 && k - 2 < n_) {
                            ybar[k - 2] += w_[i * k_stencil + j] * bar[i];
                        }
                    }
                }
            }

          private:
            std::size_t n_ = 0;
            std::vector<double> w_;
        };

        /// One row of a tridiagonal system on the slopes: `lower s_{i-1} + diag s_i + upper s_{i+1} = rhs`, and the
        /// rule parameter the right-hand side is (`param` >= 0: `rhs` is that end slope, a constant).
        template<class T>
        struct SplineRow {
            double lower = 0.0, diag = 1.0, upper = 0.0;
            T rhs = constant<T>(0.0);
            int param = -1;
        };

        /// The factors of `factor_rows`, read: m - 1 multipliers, m entries of the upper band, m reciprocal pivots.
        struct LuView {
            const double* multiplier;
            const double* upper;
            const double* inv_diag;
        };
        /// Where `factor_rows` writes them (`multiplier` may be null: not kept).
        struct LuFactors {
            double* multiplier;
            double* upper;
            double* inv_diag;
            operator LuView() const noexcept { return {multiplier, upper, inv_diag}; }
        };

        /// The LU factorization of a tridiagonal system given row by row, and the forward elimination of its
        /// right-hand side, with the arithmetic of `TridiagonalLu::factorize` and `solve`, operation for operation
        /// (the same bits), on the caller's storage: `out` receives the eliminated right-hand side, `f` the factors.
        /// Throws `math.singular` where `TridiagonalLu` does.
        template<class RowFn>
        void factor_rows(std::size_t n, RowFn&& row, double* out, const LuFactors& f) {
            const char* function = "vx::math::TridiagonalLu";
            const SplineRow<double> r0 = row(0);
            if (!(std::isfinite(r0.diag) && r0.diag != 0.0)) {
                errors::throw_singular(function, 0);
            }
            double inv = 1.0 / r0.diag;
            double up = r0.upper;
            double prev = r0.rhs;
            f.inv_diag[0] = inv;
            f.upper[0] = up;
            out[0] = prev;
            for (std::size_t i = 1; i < n; ++i) {
                const SplineRow<double> r = row(i);
                const double m = r.lower * inv;
                const double pivot = fma(-m, up, r.diag);
                const double scale = std::abs(r.diag) + std::abs(m * up);
                if (!(std::isfinite(pivot) && std::abs(pivot) > TridiagonalLu::k_pivot_tolerance * scale)) {
                    errors::throw_singular(function, i);
                }
                inv = 1.0 / pivot;
                prev = fma(-m, prev, r.rhs);
                f.inv_diag[i] = inv;
                f.upper[i] = r.upper;
                out[i] = prev;
                up = r.upper;
                if (f.multiplier != nullptr) {
                    f.multiplier[i - 1] = m;
                }
            }
        }

        /// The back substitution of `TridiagonalLu::solve` on the eliminated right-hand side `out`, in place.
        inline void back_substitute(std::size_t n, const double* upper, const double* inv_diag, double* out) noexcept {
            out[n - 1] = out[n - 1] * inv_diag[n - 1];
            for (std::size_t i = n - 1; i-- > 0;) {
                out[i] = fma(-upper[i], out[i + 1], out[i]) * inv_diag[i];
            }
        }

        /// `out = T^-1 rhs` (`TridiagonalLu::solve`, operation for operation); `out` may be `rhs`.
        inline void lu_solve(std::size_t m, const LuView& f, const double* rhs, double* out) noexcept {
            out[0] = rhs[0];
            for (std::size_t i = 1; i < m; ++i) {
                out[i] = fma(-f.multiplier[i - 1], out[i - 1], rhs[i]);
            }
            back_substitute(m, f.upper, f.inv_diag, out);
        }

        /// `out = T^-T rhs` (`TridiagonalLu::solve_transpose`, operation for operation); `out` may be `rhs`.
        inline void lu_solve_transpose(std::size_t m, const LuView& f, const double* rhs, double* out) noexcept {
            out[0] = rhs[0] * f.inv_diag[0];
            for (std::size_t i = 1; i < m; ++i) {
                out[i] = fma(-f.upper[i - 1], out[i - 1], rhs[i]) * f.inv_diag[i];
            }
            for (std::size_t i = m - 1; i-- > 0;) {
                out[i] = fma(-f.multiplier[i], out[i + 1], out[i]);
            }
        }

        /// The cyclic system of Sherman-Morrison (Press et al., Numerical Recipes, section 2.7): `A = T + u v^T`
        /// with the corners `A[0][m-1] = beta`, `A[m-1][0] = alpha` (m >= 3), `gamma = -A[0][0]`, `T` the bands
        /// with `A[0][0] - gamma` and `A[m-1][m-1] - alpha beta / gamma`, `u = (gamma, 0, .., alpha)`,
        /// `v = (1, 0, .., beta / gamma)`.
        struct Cyclic {
            double gamma, alpha, beta_over_gamma;

            /// `z = T^-1 u` from the factors of T.
            void correction(std::size_t m, const LuView& f, double* z) const noexcept {
                z[0] = gamma;
                for (std::size_t i = 1; i < m; ++i) {
                    z[i] = fma(-f.multiplier[i - 1], z[i - 1], i == m - 1 ? alpha : 0.0);
                }
                back_substitute(m, f.upper, f.inv_diag, z);
            }
            /// `sol = A^-1 rhs` from `sol = T^-1 rhs` and z, in place.
            void apply(std::size_t m, const double* z, double* sol) const noexcept {
                const double den = 1.0 + (z[0] + beta_over_gamma * z[m - 1]);
                const double f = (sol[0] + beta_over_gamma * sol[m - 1]) / den;
                for (std::size_t i = 0; i < m; ++i) {
                    sol[i] -= f * z[i];
                }
            }
        };

        /// The slopes as a linear map of the data at the branch taken: `d = E A^-1 (B y + P p)`.
        ///
        /// - `B`: one stencil row per unknown, plus a few entries outside the stencil (the wrapped row of a periodic
        ///   spline);
        /// - `P`: the rule's own data (the clamped end slopes), one entry per parameter;
        /// - `A`: the identity (local rules), a tridiagonal LU, or a cyclic tridiagonal matrix solved by
        ///   Sherman-Morrison on a tridiagonal LU;
        /// - `E`: the identity, or for a periodic spline the copy `d_{n-1} = d_0` (n - 1 unknowns).
        ///
        /// `adjoint` and `tangent` apply the transpose and the map with the factorization made at fit time (the one
        /// that gave the slopes): one forward and one backward substitution (two for the cyclic system), O(n).
        class LinearSlopes {
          public:
            enum class Solve { identity, tridiagonal, cyclic };

            struct Entry {
                std::size_t row, col;
                double w;
            };

            LinearSlopes() = default;

            /// `n` knots, `m` unknowns (n, or n - 1 for a periodic spline).
            LinearSlopes(std::size_t n, std::size_t m) : n_(n), m_(m), rows_(m, n) {}

            [[nodiscard]] std::size_t knots() const noexcept { return n_; }
            [[nodiscard]] std::size_t unknowns() const noexcept { return m_; }
            StencilRows& rows() noexcept { return rows_; }
            std::vector<Entry>& extra() noexcept { return extra_; }
            std::vector<Entry>& params() noexcept { return params_; }

            /// Makes A tridiagonal; `factor_rows` fills the storage returned.
            LuFactors tridiagonal() {
                solve_ = Solve::tridiagonal;
                lu_.assign(3 * m_, 0.0);
                double* p = lu_.data();
                return {p, p + m_, p + 2 * m_};
            }

            /// Makes A cyclic, once `tridiagonal()`'s storage holds the factors of T: z and the transposed `q = T^-T
            /// v`.
            void set_cyclic(const Cyclic& c) {
                solve_ = Solve::cyclic;
                cyclic_ = c;
                z_.assign(m_, 0.0);
                c.correction(m_, factors(), z_.data());
                std::vector<double> e(m_, 0.0);
                e[0] = 1.0;
                e[m_ - 1] = c.beta_over_gamma;
                q_.assign(m_, 0.0);
                lu_solve_transpose(m_, factors(), e.data(), q_.data());
                den_t_ = 1.0 + (c.gamma * q_[0] + c.alpha * q_[m_ - 1]);
            }

            /// `sol = A^-1 rhs` (m elements each; `sol` may be `rhs`).
            void solve(std::span<const double> rhs, std::span<double> sol) const {
                switch (solve_) {
                case Solve::identity:
                    for (std::size_t i = 0; i < m_; ++i) {
                        sol[i] = rhs[i];
                    }
                    break;
                case Solve::tridiagonal:
                    lu_solve(m_, factors(), rhs.data(), sol.data());
                    break;
                case Solve::cyclic:
                    lu_solve(m_, factors(), rhs.data(), sol.data());
                    cyclic_.apply(m_, z_.data(), sol.data());
                    break;
                }
            }

            /// `sol = A^-T rhs`.
            void solve_transpose(std::span<const double> rhs, std::span<double> sol) const {
                switch (solve_) {
                case Solve::identity:
                    for (std::size_t i = 0; i < m_; ++i) {
                        sol[i] = rhs[i];
                    }
                    break;
                case Solve::tridiagonal:
                    lu_solve_transpose(m_, factors(), rhs.data(), sol.data());
                    break;
                case Solve::cyclic: {
                    lu_solve_transpose(m_, factors(), rhs.data(), sol.data());
                    const double f = (cyclic_.gamma * sol[0] + cyclic_.alpha * sol[m_ - 1]) / den_t_;
                    for (std::size_t i = 0; i < m_; ++i) {
                        sol[i] -= f * q_[i];
                    }
                    break;
                }
                }
            }

            /// `ybar += J_y^T dbar`, `pbar += J_p^T dbar` (`pbar` empty: left out).
            void adjoint(std::span<const double> dbar, std::span<double> ybar, std::span<double> pbar) const {
                std::vector<double> g(m_);
                for (std::size_t i = 0; i < m_; ++i) {
                    g[i] = dbar[i];
                }
                if (m_ < n_) { // periodic: d_{n-1} is d_0
                    g[0] += dbar[n_ - 1];
                }
                solve_transpose(g, g);
                rows_.add_transpose(g, ybar);
                for (const Entry& e : extra_) {
                    ybar[e.col] += e.w * g[e.row];
                }
                if (!pbar.empty()) {
                    for (const Entry& e : params_) {
                        pbar[e.col] += e.w * g[e.row];
                    }
                }
            }

            /// `dd = J_y dy + J_p dp` (`dp` empty: zero).
            void tangent(std::span<const double> dy, std::span<const double> dp, std::span<double> dd) const {
                std::vector<double> r(m_);
                for (std::size_t i = 0; i < m_; ++i) {
                    r[i] = rows_.dot(i, dy);
                }
                for (const Entry& e : extra_) {
                    r[e.row] += e.w * dy[e.col];
                }
                if (!dp.empty()) {
                    for (const Entry& e : params_) {
                        r[e.row] += e.w * dp[e.col];
                    }
                }
                solve(r, std::span<double>(dd.data(), m_));
                if (m_ < n_) {
                    dd[n_ - 1] = dd[0];
                }
            }

          private:
            std::size_t n_ = 0, m_ = 0;
            StencilRows rows_;
            std::vector<Entry> extra_, params_;
            [[nodiscard]] LuView factors() const noexcept {
                const double* p = lu_.data();
                return {p, p + m_, p + 2 * m_};
            }

            Solve solve_ = Solve::identity;
            std::vector<double> lu_; ///< multipliers, upper band, reciprocal pivots: m each
            Cyclic cyclic_{};
            std::vector<double> z_, q_;
            double den_t_ = 1.0;
        };

        /// A filter applied to the slopes of a base rule: at each knot the base slope is kept (`pass`) or replaced by a
        /// local quantity whose stencil row is kept (a zero row for a zeroed slope).
        template<class BaseState>
        class FilteredSlopes {
          public:
            FilteredSlopes(BaseState base, std::size_t n) : base_(std::move(base)), pass_(n, 1), rows_(n, n) {}

            void replace(std::size_t i, const Lin& v) noexcept {
                pass_[i] = 0;
                rows_.set(i, v);
            }
            [[nodiscard]] bool passed(std::size_t i) const noexcept { return pass_[i] != 0; }
            [[nodiscard]] const BaseState& base() const noexcept { return base_; }

            void adjoint(std::span<const double> dbar, std::span<double> ybar, std::span<double> pbar) const {
                const std::size_t n = pass_.size();
                std::vector<double> through(n), replaced(n);
                for (std::size_t i = 0; i < n; ++i) {
                    through[i] = pass_[i] ? dbar[i] : 0.0;
                    replaced[i] = pass_[i] ? 0.0 : dbar[i];
                }
                rows_.add_transpose(replaced, ybar);
                base_.adjoint(through, ybar, pbar);
            }

            void tangent(std::span<const double> dy, std::span<const double> dp, std::span<double> dd) const {
                base_.tangent(dy, dp, dd);
                for (std::size_t i = 0; i < pass_.size(); ++i) {
                    if (!pass_[i]) {
                        dd[i] = rows_.dot(i, dy);
                    }
                }
            }

          private:
            BaseState base_;
            std::vector<unsigned char> pass_;
            StencilRows rows_;
        };

        /// The checks of every rule. The knots are tested in one pass without an early exit (it vectorizes), and
        /// searched again for the first bad one only when the test fails.
        inline void check_slope_input(const char* function, std::span<const double> x, std::size_t ny, std::size_t nd) {
            const std::size_t n = x.size();
            if (n == 0) {
                errors::throw_empty(function);
            }
            if (ny != n) {
                errors::throw_size_mismatch(function, n, ny);
            }
            if (nd != n) {
                errors::throw_size_mismatch(function, n, nd);
            }
            constexpr double big = std::numeric_limits<double>::max();
            std::size_t bad = std::abs(x[0]) <= big ? 0 : 1;
            for (std::size_t i = 1; i < n; ++i) {
                bad += static_cast<std::size_t>(!((x[i] > x[i - 1]) & (std::abs(x[i]) <= big)));
            }
            if (bad != 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    if (!(std::isfinite(x[i]) && (i == 0 || x[i] > x[i - 1]))) {
                        errors::throw_invalid(function, "the knots must be finite and strictly increasing", i);
                    }
                }
            }
        }

        inline void check_parameters(const char* function, std::size_t want, std::size_t got) {
            if (got != 0 && got != want) {
                errors::throw_size_mismatch(function, want, got);
            }
        }

        /// The three-point end slope of QuantLib (`Parabolic`, `FritschButland`) and SciPy's PCHIP before its shape
        /// limits: the slope at knot `e` of the parabola through e and its two neighbours on one side. `a` is the
        /// interval next to e, `b` the one after it.
        template<class T>
        T three_point_end(const Stencil<T>& s, std::size_t a, std::size_t b) noexcept {
            const double ha = s.h(a), hb = s.h(b);
            return ((2.0 * ha + hb) * s.secant(a) - ha * s.secant(b)) / (ha + hb);
        }

        /// The plain path of a local rule: `rule.slope(s, i, n)` at the two end knots (and every knot for n < 3),
        /// `rule.interior(s, i)` in between, in a loop without the end tests.
        /// A rule with `k_reciprocal_secants` reads `1 / S_k` (`inv_secant`): they are computed first, into `work`.
        template<class Rule>
        void local_plain(const Rule& rule, std::span<const double> x, std::span<const double> y,
                         std::span<const double> secants, std::span<double> work, std::span<double> d) {
            const std::size_t n = x.size();
            const double* inv = nullptr;
            if constexpr (RuleAccess::reciprocal_secants<Rule>()) {
                double* __restrict r = work.data();
                const double* __restrict sk = secants.data();
                for (std::size_t k = 0; k + 1 < n; ++k) {
                    r[k] = 1.0 / sk[k];
                }
                inv = r;
            }
            const Stencil<double> s(x.data(), y.data(), secants.data(), inv);
            if (n < 3) {
                for (std::size_t i = 0; i < n; ++i) {
                    d[i] = RuleAccess::slope(rule, s, i, n);
                }
                return;
            }
            d[0] = RuleAccess::slope(rule, s, 0, n);
            double* out = d.data();
            for (std::size_t i = 1; i + 1 < n; ++i) {
                out[i] = RuleAccess::interior(rule, s, i);
            }
            d[n - 1] = RuleAccess::slope(rule, s, n - 1, n);
        }

        /// The state path of a local rule: every slope as `Lin`, its value written to `d` and its row kept.
        template<class Rule>
        LinearSlopes local_state(const Rule& rule, std::span<const double> x, std::span<const double> y,
                                 std::span<double> d) {
            const std::size_t n = x.size();
            const LinData data(x, y);
            LinearSlopes st(n, n);
            for (std::size_t i = 0; i < n; ++i) {
                const Lin v = RuleAccess::slope(rule, data.at(i), i, n);
                d[i] = v.v;
                st.rows().set(i, v);
            }
            return st;
        }

    } // namespace detail

    /// The members every rule gets (CRTP): the plain slopes `slopes` from the rule's private plain path, and the
    /// stateless maps `slopes_adjoint` and `slopes_tangent` from its `fit_slopes` (the slopes and their state). What
    /// a rule shows besides: `parameters` (how many of its own data the adjoint and the tangent carry), `State`, and
    /// its data (`ClampedSpline::d0`, a filter's `base`). Its plumbing is private, for `detail::RuleAccess`.
    template<class Rule>
    class SlopeRuleBase {
      public:
        /// The slopes `d` of the data (n elements each).
        void slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            detail::check_slope_input("vx::math::interp::slopes", x, y.size(), d.size());
            const std::size_t n = x.size();
            const auto scratch = std::make_unique_for_overwrite<double[]>(3 * n);
            if constexpr (detail::reads_secants<Rule>) {
                detail::fill_secants(x.data(), y.data(), scratch.get(), n);
            }
            detail::RuleAccess::slopes_from_secants(self(), x, y, std::span<const double>(scratch.get(), n - 1),
                                                    std::span<double>(scratch.get() + n, 2 * n), d);
        }
        /// `ybar += J_d^T dbar` (and, with `pbar`, the adjoints of the rule's own data): refits, so it costs a fit;
        /// keep the state of `fit_slopes` to apply it many times.
        void slopes_adjoint(std::span<const double> x, std::span<const double> y, std::span<const double> dbar,
                            std::span<double> ybar, std::span<double> pbar = {}) const {
            detail::check_slope_input("vx::math::interp::slopes_adjoint", x, dbar.size(), ybar.size());
            std::vector<double> d(y.size());
            self().fit_slopes(x, y, d).adjoint(dbar, ybar, pbar);
        }
        /// `dd = J_d dy` (plus `J_p dp` with `dp`).
        void slopes_tangent(std::span<const double> x, std::span<const double> y, std::span<const double> dy,
                            std::span<double> dd, std::span<const double> dp = {}) const {
            detail::check_slope_input("vx::math::interp::slopes_tangent", x, dy.size(), dd.size());
            std::vector<double> d(y.size());
            self().fit_slopes(x, y, d).tangent(dy, dp, dd);
        }

      private:
        const Rule& self() const noexcept { return static_cast<const Rule&>(*this); }
    };

    // ---- Splines ----------------------------------------------------------------------------------------------------

    namespace detail {

        enum class SplineEnd { natural, clamped, not_a_knot };

        /// SciPy's `CubicSpline` system on the slopes (`_cubic.py`): row i (0 < i < n - 1) is
        /// `h_i s_{i-1} + 2 (h_{i-1} + h_i) s_i + h_{i-1} s_{i+1} = 3 (h_i S_{i-1} + h_{i-1} S_i)`, and the end rows
        /// are the boundary conditions: natural (`bc_type=(2, 0.0)`), clamped (`(1, value)`) or not-a-knot. SciPy's
        /// small cases: not-a-knot at n = 2 is the secant line and at n = 3 the parabola through the three points.
        /// One knot: the row `s_0 = 0`, or the clamped value (the left one).
        template<class S, class T = decltype(std::declval<const S&>().secant(0))>
        SplineRow<T> spline_row(const S& s, std::size_t i, std::size_t n, SplineEnd left, SplineEnd right, double d0,
                                double dn) noexcept {
            SplineRow<T> r;
            if (n == 1) {
                if (left == SplineEnd::clamped) {
                    r.rhs = constant<T>(d0);
                    r.param = 0;
                }
                return r;
            }
            const bool both_not_a_knot = left == SplineEnd::not_a_knot && right == SplineEnd::not_a_knot;
            if (n == 2 && both_not_a_knot) { // the secant, at both knots
                r.rhs = s.secant(0);
                return r;
            }
            if (n == 3 && both_not_a_knot) { // the parabola: s0 + s1 = 2 S0, (row 1), s1 + s2 = 2 S1
                const double h0 = s.x(1) - s.x(0), h1 = s.x(2) - s.x(1);
                if (i == 0) {
                    r.upper = 1.0;
                    r.rhs = 2.0 * s.secant(0);
                } else if (i == 1) {
                    r.lower = h1;
                    r.diag = 2.0 * (h0 + h1);
                    r.upper = h0;
                    r.rhs = 3.0 * (h0 * s.secant(1) + h1 * s.secant(0));
                } else {
                    r.lower = 1.0;
                    r.rhs = 2.0 * s.secant(1);
                }
                return r;
            }
            if (i > 0 && i + 1 < n) {
                const double hl = s.h(i - 1), hr = s.h(i);
                r.lower = hr;
                r.diag = 2.0 * (hl + hr);
                r.upper = hl;
                r.rhs = 3.0 * (hr * s.secant(i - 1) + hl * s.secant(i));
                return r;
            }
            if (i == 0) {
                const double h0 = s.h(0);
                switch (left) {
                case SplineEnd::natural: // 2 h0 s0 + h0 s1 = 3 (y1 - y0)
                    r.rhs = 3.0 * (s.y(1) - s.y(0));
                    r.diag = 2.0 * h0;
                    r.upper = h0;
                    break;
                case SplineEnd::clamped:
                    r.rhs = constant<T>(d0);
                    r.param = 0;
                    break;
                case SplineEnd::not_a_knot: { // h1 s0 + (x2 - x0) s1 = ((h0 + 2 w) h1 S0 + h0^2 S1) / w, w = x2 - x0
                    const double h1 = s.h(1), w = s.x(2) - s.x(0);
                    r.rhs = ((h0 + 2.0 * w) * h1 * s.secant(0) + h0 * h0 * s.secant(1)) / w;
                    r.diag = h1;
                    r.upper = w;
                    break;
                }
                }
                return r;
            }
            const std::size_t e = n - 1;
            const double hl = s.h(e - 1);
            switch (right) {
            case SplineEnd::natural: // h s_{n-2} + 2 h s_{n-1} = 3 (y_{n-1} - y_{n-2})
                r.rhs = 3.0 * (s.y(e) - s.y(e - 1));
                r.diag = 2.0 * hl;
                r.lower = hl;
                break;
            case SplineEnd::clamped:
                r.rhs = constant<T>(dn);
                r.param = 1;
                break;
            case SplineEnd::not_a_knot: {
                const double hll = s.h(e - 2), w = s.x(e) - s.x(e - 2);
                r.rhs = (hl * hl * s.secant(e - 2) + (2.0 * w + hl) * hll * s.secant(e - 1)) / w;
                r.diag = hll;
                r.lower = w;
                break;
            }
            }
            return r;
        }

        /// The plain spline: the rows, factored and solved in place (`work`: 2 n doubles).
        inline void spline_plain(std::span<const double> x, std::span<const double> y, std::span<double> work,
                                 std::span<double> d, SplineEnd left, SplineEnd right, double d0, double dn) {
            const std::size_t n = x.size();
            const SecantStencil s(x.data(), y.data());
            const LuFactors f{nullptr, work.data(), work.data() + n};
            factor_rows(n, [&](std::size_t i) { return spline_row(s, i, n, left, right, d0, dn); }, d.data(), f);
            back_substitute(n, f.upper, f.inv_diag, d.data());
        }

        /// The state of a spline: the plain solve, its factors kept, and the rows of `B` (forward mode).
        inline LinearSlopes spline_state(const char* function, std::span<const double> x, std::span<const double> y,
                                         std::span<double> d, SplineEnd left, SplineEnd right, double d0, double dn) {
            check_slope_input(function, x, y.size(), d.size());
            const std::size_t n = x.size();
            LinearSlopes st(n, n);
            const SecantStencil s(x.data(), y.data());
            const LuFactors f = st.tridiagonal();
            factor_rows(n, [&](std::size_t i) { return spline_row(s, i, n, left, right, d0, dn); }, d.data(), f);
            back_substitute(n, f.upper, f.inv_diag, d.data());
            const LinData data(x, y);
            for (std::size_t i = 0; i < n; ++i) {
                const SplineRow<Lin> r = spline_row(data.at(i), i, n, left, right, d0, dn);
                st.rows().set(i, r.rhs);
                if (r.param >= 0) {
                    st.params().push_back({i, static_cast<std::size_t>(r.param), 1.0});
                }
            }
            return st;
        }

    } // namespace detail

    /// The natural cubic spline: C2, zero second derivative at both end knots (SciPy `CubicSpline(bc_type="natural")`,
    /// QuantLib `CubicNaturalSpline`, Vector's `NaturalCubicSpline`). A tridiagonal solve on the slopes; J depends on
    /// the knots only. n = 1: slope 0; n = 2: the secant line.
    class NaturalSpline : public SlopeRuleBase<NaturalSpline> {
      public:
        static constexpr std::size_t parameters = 0;
        using State = detail::LinearSlopes;
        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::spline_state("vx::math::interp::NaturalSpline", x, y, d, detail::SplineEnd::natural,
                                        detail::SplineEnd::natural, 0.0, 0.0);
        }

      private:
        friend struct detail::RuleAccess;

        static constexpr bool k_computes_secants = true;

        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double>,
                                 std::span<double> work, std::span<double> d) const {
            detail::spline_plain(x, y, work, d, detail::SplineEnd::natural, detail::SplineEnd::natural, 0.0, 0.0);
        }
    };

    /// The clamped cubic spline: C2, with the given slopes `d0` at the first knot and `dn` at the last (SciPy
    /// `bc_type=((1, d0), (1, dn))`, QuantLib `FirstDerivative`). The two end slopes are data of the rule: the state's
    /// `adjoint` gives their adjoints in `pbar = (d0bar, dnbar)` and `tangent` takes their perturbations in `dp`.
    /// n = 1: the slope d0 (dn is not used); n = 2: the Hermite cubic with the two given slopes.
    class ClampedSpline : public SlopeRuleBase<ClampedSpline> {
      public:
        static constexpr std::size_t parameters = 2;
        using State = detail::LinearSlopes;
        double d0 = 0.0;
        double dn = 0.0;

        ClampedSpline() = default;
        ClampedSpline(double left_slope, double right_slope) : d0(left_slope), dn(right_slope) {}

        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::spline_state("vx::math::interp::ClampedSpline", x, y, d, detail::SplineEnd::clamped,
                                        detail::SplineEnd::clamped, d0, dn);
        }

      private:
        friend struct detail::RuleAccess;

        static constexpr bool k_computes_secants = true;

        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double>,
                                 std::span<double> work, std::span<double> d) const {
            detail::spline_plain(x, y, work, d, detail::SplineEnd::clamped, detail::SplineEnd::clamped, d0, dn);
        }
    };

    /// The not-a-knot cubic spline: C3 across the second and the last-but-one knots (SciPy's default `CubicSpline`,
    /// QuantLib `NotAKnot`). Any cubic is reproduced exactly. n = 1: slope 0; n = 2: the secant line; n = 3: the
    /// parabola through the three points (SciPy's special cases).
    class NotAKnot : public SlopeRuleBase<NotAKnot> {
      public:
        static constexpr std::size_t parameters = 0;
        using State = detail::LinearSlopes;
        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::spline_state("vx::math::interp::NotAKnot", x, y, d, detail::SplineEnd::not_a_knot,
                                        detail::SplineEnd::not_a_knot, 0.0, 0.0);
        }

      private:
        friend struct detail::RuleAccess;

        static constexpr bool k_computes_secants = true;

        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double>,
                                 std::span<double> work, std::span<double> d) const {
            detail::spline_plain(x, y, work, d, detail::SplineEnd::not_a_knot, detail::SplineEnd::not_a_knot, 0.0, 0.0);
        }
    };

    /// The periodic cubic spline: C2 with the first and last knots identified, so the slopes and second derivatives
    /// match there (SciPy `bc_type="periodic"`). Requires `y_0 == y_{n-1}` (as SciPy does) or throws
    /// `argument.invalid`. The n - 1 unknowns solve a cyclic tridiagonal system (Sherman-Morrison on a tridiagonal LU;
    /// SciPy condenses the same system), then `d_{n-1} = d_0`. Only the interpolant is periodic: the tails of a curve
    /// are flat, linear or extended as for any other fit, not periodic. J depends on the knots only, and is the map of
    /// every value including y_{n-1} (a perturbation that keeps the data periodic has dy_0 == dy_{n-1}). n = 1: slope
    /// 0; n = 2: the secant (0); n = 3: SciPy's closed form `(S0 / h0 + S1 / h1) / (1 / h0 + 1 / h1)` at every knot.
    class PeriodicSpline : public SlopeRuleBase<PeriodicSpline> {
      public:
        static constexpr std::size_t parameters = 0;
        using State = detail::LinearSlopes;

        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            using namespace detail;
            check_slope_input(k_name, x, y.size(), d.size());
            check_periodic(y);
            const std::size_t n = x.size();
            if (n <= 3) {
                return local_state(PeriodicSpline{}, x, y, d);
            }
            const std::size_t m = n - 1;
            LinearSlopes st(n, m);
            std::vector<double> z(m);
            st.set_cyclic(solve(x, y, d, st.tridiagonal(), z.data()));
            const LinData data(x, y);
            for (std::size_t i = 1; i < m; ++i) {
                st.rows().set(i, row(data.at(i), i, n).rhs);
            }
            const double hp = data.plain().h(n - 2), h0 = data.plain().h(0);
            st.extra().push_back({0, n - 2, -3.0 * h0 / hp});
            st.extra().push_back({0, n - 1, 3.0 * h0 / hp});
            st.extra().push_back({0, 0, -3.0 * hp / h0});
            st.extra().push_back({0, 1, 3.0 * hp / h0});
            return st;
        }

      private:
        friend struct detail::RuleAccess;

        static constexpr bool k_computes_secants = true;

        /// The slope at knot i for n <= 3 (the closed forms).
        template<class S, class T = decltype(std::declval<const S&>().secant(0))>
        static T slope(const S& s, std::size_t, std::size_t n) noexcept {
            if (n == 1) {
                return detail::constant<T>(0.0);
            }
            if (n == 2) {
                return s.secant(0);
            }
            const double h0 = s.h(0), h1 = s.h(1);
            return (s.secant(0) / h0 + s.secant(1) / h1) / (1.0 / h0 + 1.0 / h1);
        }
        /// Row i of the cyclic system (n >= 4, m = n - 1 unknowns). Row 0 wraps around: the interval before knot 0 is
        /// the last one, h_{n-2}, with the secant S_{n-2}; its right-hand side `3 (h0 S_{n-2} + h_{n-2} S_0)` reads
        /// y_{n-2}, y_{n-1}, y_0 and y_1, outside the stencil: its derivative is in the state's `extra` entries.
        template<class S, class T = decltype(std::declval<const S&>().secant(0))>
        static detail::SplineRow<T> row(const S& s, std::size_t i, std::size_t n) noexcept {
            const std::size_t m = n - 1;
            detail::SplineRow<T> r;
            if (i == 0) {
                const double hp = s.h(n - 2), h0 = s.h(0);
                r.diag = 2.0 * (hp + h0);
                r.upper = hp;
                if constexpr (std::is_same_v<T, double>) {
                    r.rhs = 3.0 * (h0 * s.secant(n - 2) + hp * s.secant(0));
                }
                return r;
            }
            const double hl = s.h(i - 1), hr = s.h(i);
            r.lower = hr;
            r.diag = 2.0 * (hl + hr);
            r.upper = i + 1 < m ? hl : 0.0;
            r.rhs = 3.0 * (hr * s.secant(i - 1) + hl * s.secant(i));
            return r;
        }
        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double>,
                                 std::span<double> work, std::span<double> d) const {
            const std::size_t n = x.size();
            check_periodic(y);
            if (n <= 3) {
                const detail::SecantStencil s(x.data(), y.data());
                for (std::size_t i = 0; i < n; ++i) {
                    d[i] = slope(s, i, n);
                }
                return;
            }
            const auto z = std::make_unique_for_overwrite<double[]>(2 * n);
            const detail::LuFactors f{z.get() + n, work.data(), work.data() + n};
            solve(x, y, d, f, z.get());
        }

        static constexpr const char* k_name = "vx::math::interp::PeriodicSpline";

        static void check_periodic(std::span<const double> y) {
            const std::size_t n = y.size();
            if (y[0] != y[n - 1]) {
                errors::throw_invalid(k_name, "periodic data must have y[0] == y[n - 1]", n - 1);
            }
        }

        /// The slopes (n >= 4): T (the cyclic matrix less the corners' outer product) factored into `f`, `d = T^-1
        /// rhs`, `z = T^-1 u`, then Sherman-Morrison, then `d_{n-1} = d_0`. Both paths run this, so they agree to the
        /// bit.
        static detail::Cyclic solve(std::span<const double> x, std::span<const double> y, std::span<double> d,
                                    const detail::LuFactors& f, double* z) {
            using namespace detail;
            const std::size_t n = x.size(), m = n - 1;
            const SecantStencil s(x.data(), y.data());
            const SplineRow<double> r0 = row(s, 0, n);
            // Corners: s_{n-2} in row 0 (weight h0) and s_0 (= s_{n-1}) in row n - 2 (weight h_{n-3}).
            const double alpha = s.h(n - 3), beta = s.h(0);
            const double gamma = -r0.diag;
            const Cyclic c{gamma, alpha, beta / gamma};
            const auto t_row = [&](std::size_t i) {
                SplineRow<double> r = i == 0 ? r0 : row(s, i, n);
                if (i == 0) {
                    r.diag -= gamma;
                }
                if (i == m - 1) {
                    r.diag -= alpha * c.beta_over_gamma;
                }
                return r;
            };
            factor_rows(m, t_row, d.data(), f);
            back_substitute(m, f.upper, f.inv_diag, d.data());
            c.correction(m, f, z);
            c.apply(m, z, d.data());
            d[n - 1] = d[0];
            return c;
        }
    };

    // ---- Local rules --------------------------------------------------------------------------------------------

    /// A local rule's two paths from its formula (CRTP): `Rule::slope(s, i, n)` at any knot and `Rule::interior(s,
    /// i)` at 0 < i < n - 1, both templates over the number type of the stencil `s`.
    template<class Rule>
    class LocalRule : public SlopeRuleBase<Rule> {
      public:
        static constexpr std::size_t parameters = 0;
        using State = detail::LinearSlopes;

        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            detail::check_slope_input(detail::RuleAccess::name<Rule>(), x, y.size(), d.size());
            return detail::local_state(static_cast<const Rule&>(*this), x, y, d);
        }

      private:
        friend struct detail::RuleAccess;

        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double> secants,
                                 std::span<double> work, std::span<double> d) const {
            detail::local_plain(static_cast<const Rule&>(*this), x, y, secants, work, d);
        }
    };

    /// The Bessel slopes: at an interior knot, the slope of the parabola through it and its two neighbours,
    /// `(h_{i-1} S_i + h_i S_{i-1}) / (h_{i-1} + h_i)`; at the ends, that of the parabola through the first (last)
    /// three knots (QuantLib `Parabolic`, its arithmetic). Reproduces quadratics. J depends on the knots only. n = 1:
    /// slope 0; n = 2: the secant.
    class Bessel : public LocalRule<Bessel> {
      private:
        friend struct detail::RuleAccess;

        static constexpr const char* k_name = "vx::math::interp::Bessel";

        template<class T>
        static T slope(const detail::Stencil<T>& s, std::size_t i, std::size_t n) noexcept {
            if (n == 1) {
                return detail::constant<T>(0.0);
            }
            if (n == 2) {
                return s.secant(0);
            }
            if (i == 0) {
                return detail::three_point_end(s, 0, 1);
            }
            if (i == n - 1) {
                return detail::three_point_end(s, n - 2, n - 3);
            }
            return interior(s, i);
        }
        template<class T>
        VX_INLINE static T interior(const detail::Stencil<T>& s, std::size_t i) noexcept {
            const double hl = s.h(i - 1), hr = s.h(i);
            return (hl * s.secant(i) + hr * s.secant(i - 1)) / (hr + hl);
        }
    };

    /// Vector's tangents of `MonotoneCubic` before its filter: the plain mean of the two secants inside,
    /// `(m_{i-1} + m_i) / 2` with `m_k = (y_{k+1} - y_k) (1 / h_k)`, and the three-point end slope written as Vector
    /// does (`m_0 w_0 + m_1 w_1`). J depends on the knots only. n = 1: slope 0; n = 2: the secant.
    class SecantMean : public LocalRule<SecantMean> {
      private:
        friend struct detail::RuleAccess;

        static constexpr const char* k_name = "vx::math::interp::SecantMean";

        template<class T>
        static T slope(const detail::Stencil<T>& s, std::size_t i, std::size_t n) noexcept {
            if (n == 1) {
                return detail::constant<T>(0.0);
            }
            if (n == 2) {
                return m(s, 0);
            }
            if (i == 0 || i == n - 1) {
                const std::size_t a = i == 0 ? 0 : n - 2, b = i == 0 ? 1 : n - 3;
                const double ha = s.h(a), hb = s.h(b);
                const double denom = ha + hb;
                const double w0 = (2.0 * ha + hb) / denom, w1 = -ha / denom;
                return m(s, a) * w0 + m(s, b) * w1;
            }
            return interior(s, i);
        }
        template<class T>
        VX_INLINE static T interior(const detail::Stencil<T>& s, std::size_t i) noexcept {
            return (m(s, i - 1) + m(s, i)) * 0.5;
        }

        /// Vector's secant, by the reciprocal of the width.
        template<class T>
        static T m(const detail::Stencil<T>& s, std::size_t k) noexcept {
            return (s.y(k + 1) - s.y(k)) * (1.0 / s.h(k));
        }
    };

    /// SciPy's `PchipInterpolator`, exactly: inside, 0 where the two secants differ in sign or either is 0, else the
    /// weighted harmonic mean `1 / ((w1 / S_{i-1} + w2 / S_i) / (w1 + w2))`, `w1 = 2 h_i + h_{i-1}`,
    /// `w2 = h_i + 2 h_{i-1}` (Fritsch and Butland 1984); at the ends the three-point slope, set to 0 when its sign is
    /// not that of the end secant, and to 3 times the end secant when the first two secants differ in sign and it is
    /// larger than that (Moler, Numerical Computing with MATLAB, `pchiptx`). Monotone data gives a monotone curve.
    /// J: the branch the comparisons choose (a zero secant takes the zero branch; at |d| = 3 |S| the unclipped one).
    /// n = 1: slope 0; n = 2: the secant.
    class Pchip : public LocalRule<Pchip> {
      private:
        friend struct detail::RuleAccess;

        static constexpr const char* k_name = "vx::math::interp::Pchip";

        template<class T>
        static T slope(const detail::Stencil<T>& s, std::size_t i, std::size_t n) noexcept {
            using namespace detail;
            if (n == 1) {
                return constant<T>(0.0);
            }
            if (n == 2) {
                return s.secant(0);
            }
            if (i == 0 || i == n - 1) {
                const std::size_t a = i == 0 ? 0 : n - 2, b = i == 0 ? 1 : n - 3;
                const T m0 = s.secant(a), m1 = s.secant(b);
                const T e = three_point_end(s, a, b);
                if (signs_differ(value_of(e), value_of(m0))) {
                    return constant<T>(0.0);
                }
                if (signs_differ(value_of(m0), value_of(m1)) && std::abs(value_of(e)) > 3.0 * std::abs(value_of(m0))) {
                    return 3.0 * m0;
                }
                return e;
            }
            return interior(s, i);
        }
        template<class T>
        VX_INLINE static T interior(const detail::Stencil<T>& s, std::size_t i) noexcept {
            using namespace detail;
            const T ml = s.secant(i - 1), mr = s.secant(i);
            const double hl = s.h(i - 1), hr = s.h(i);
            const double w1 = 2.0 * hr + hl, w2 = hr + 2.0 * hl;
            const T mean = 1.0 / ((w1 / ml + w2 / mr) / (w1 + w2));
            const double l = value_of(ml), r = value_of(mr);
            const bool zero = signs_differ(r, l) | (r == 0.0) | (l == 0.0);
            return pick(zero, constant<T>(0.0), mean);
        }
    };

    /// QuantLib's `FritschButland` slopes, as its CubicInterpolation defines them: inside,
    /// `3 Smin Smax / (Smax + 2 Smin)` with `Smin = min(S_{i-1}, S_i)` and `Smax = max(..)` as signed numbers (so
    /// decreasing data is not the mirror of increasing data, and secants of opposite signs give a slope of either
    /// sign), with QuantLib's ±DBL_MAX (0 when a secant is 0) when the denominator is 0; at the ends the three-point
    /// slope. Where the data turns (secants of opposite signs), `Smax + 2 Smin` can be near 0 and the slope is then
    /// unbounded: on noisy data its terms reach 100 times the values (tools/interp_compare), and the value of such a
    /// cell is only good to a few ulp of those terms. QuantLib uses it with its monotonic filter
    /// (`HymanExtended<QuantLibFritschButland>`); for anything else `Pchip` is the published Fritsch-Butland rule. J:
    /// the branch taken (a tie between the secants takes the first). n = 1: slope 0; n = 2: the secant.
    class QuantLibFritschButland : public LocalRule<QuantLibFritschButland> {
      private:
        friend struct detail::RuleAccess;

        static constexpr const char* k_name = "vx::math::interp::QuantLibFritschButland";

        template<class T>
        static T slope(const detail::Stencil<T>& s, std::size_t i, std::size_t n) noexcept {
            if (n == 1) {
                return detail::constant<T>(0.0);
            }
            if (n == 2) {
                return s.secant(0);
            }
            if (i == 0) {
                return detail::three_point_end(s, 0, 1);
            }
            if (i == n - 1) {
                return detail::three_point_end(s, n - 2, n - 3);
            }
            return interior(s, i);
        }
        template<class T>
        VX_INLINE static T interior(const detail::Stencil<T>& s, std::size_t i) noexcept {
            using namespace detail;
            constexpr double big = std::numeric_limits<double>::max();
            const T a = s.secant(i - 1), b = s.secant(i);
            const T smin = min_of(a, b), smax = max_of(a, b);
            const T den = smax + 2.0 * smin;
            const T full = 3.0 * smin * smax / den;
            const double p = value_of(smin) * value_of(smax);
            const double vanished = p < 0.0 ? -big : (p == 0.0 ? 0.0 : big);
            return pick(value_of(den) == 0.0, constant<T>(vanished), full);
        }
    };

    /// QuantLib's `Kruger` slopes (Kruger, "Constrained cubic spline interpolation"): inside, 0 where the secants
    /// differ in sign, else their harmonic mean `2 / (1 / S_{i-1} + 1 / S_i)`; at the ends `(3 S - d_next) / 2` with
    /// the end secant S and the slope of the next knot. J: the branch taken; where a secant is 0 (the switching point)
    /// the zero branch's row (0). n = 1: slope 0; n = 2: the secant.
    class Kruger : public LocalRule<Kruger> {
      private:
        friend struct detail::RuleAccess;

        static constexpr const char* k_name = "vx::math::interp::Kruger";
        static constexpr bool k_reciprocal_secants = true;

        template<class T>
        static T slope(const detail::Stencil<T>& s, std::size_t i, std::size_t n) noexcept {
            if (n == 1) {
                return detail::constant<T>(0.0);
            }
            if (n == 2) {
                return s.secant(0);
            }
            if (i == 0) {
                return (3.0 * s.secant(0) - interior(s, 1)) / 2.0;
            }
            if (i == n - 1) {
                return (3.0 * s.secant(n - 2) - interior(s, n - 2)) / 2.0;
            }
            return interior(s, i);
        }
        template<class T>
        VX_INLINE static T interior(const detail::Stencil<T>& s, std::size_t i) noexcept {
            using namespace detail;
            const T a = s.secant(i - 1), b = s.secant(i);
            const T mean = 2.0 / (s.inv_secant(i - 1) + s.inv_secant(i));
            const double va = value_of(a), vb = value_of(b);
            // A zero secant: QuantLib's value (0), and the zero branch's row.
            const T at_zero = pick((va == 0.0) | (vb == 0.0), constant<T>(value_of(mean)), mean);
            return pick(va * vb < 0.0, constant<T>(0.0), at_zero);
        }
    };

    /// QuantLib's `Harmonic` slopes: inside, 0 where `S_{i-1} S_i <= 0`, else the weighted harmonic mean
    /// `(w1 + w2) / (w1 / S_{i-1} + w2 / S_i)` (PCHIP's, in QuantLib's arithmetic); at the ends the three-point slope,
    /// 0 when it has the opposite sign of the end secant, 3 times the end secant when the first two secants differ in
    /// sign and it is larger. Differs from `Pchip` only in the ends' tests (a zero end secant keeps the three-point
    /// slope here). J: the branch taken. n = 1: slope 0; n = 2: the secant.
    class Harmonic : public LocalRule<Harmonic> {
      private:
        friend struct detail::RuleAccess;

        static constexpr const char* k_name = "vx::math::interp::Harmonic";

        template<class T>
        static T slope(const detail::Stencil<T>& s, std::size_t i, std::size_t n) noexcept {
            using namespace detail;
            if (n == 1) {
                return constant<T>(0.0);
            }
            if (n == 2) {
                return s.secant(0);
            }
            if (i == 0 || i == n - 1) {
                const std::size_t a = i == 0 ? 0 : n - 2, b = i == 0 ? 1 : n - 3;
                const double ha = s.h(a), hb = s.h(b);
                const T sa = s.secant(a), sb = s.secant(b);
                const T e = ((2.0 * ha + hb) * sa - ha * sb) / (hb + ha);
                if (value_of(e) * value_of(sa) < 0.0) {
                    return constant<T>(0.0);
                }
                if (value_of(sa) * value_of(sb) < 0.0 && std::abs(value_of(e)) > std::abs(3.0 * value_of(sa))) {
                    return 3.0 * sa;
                }
                return e;
            }
            return interior(s, i);
        }
        template<class T>
        VX_INLINE static T interior(const detail::Stencil<T>& s, std::size_t i) noexcept {
            using namespace detail;
            const double hl = s.h(i - 1), hr = s.h(i);
            const double w1 = 2.0 * hr + hl, w2 = hr + 2.0 * hl;
            const T a = s.secant(i - 1), b = s.secant(i);
            const T mean = (w1 + w2) / (w1 / a + w2 / b);
            return pick(value_of(a) * value_of(b) <= 0.0, constant<T>(0.0), mean);
        }
    };

    namespace detail {

        /// SciPy's `Akima1DInterpolator` slopes (method "akima" or "makima"), operation for operation: the secants
        /// padded with two linear extrapolations on each side (`p`), the weights `f1 = |p_{i+3} - p_{i+2}|`,
        /// `f2 = |p_{i+1} - p_i|` (makima adds half of `|p_{i+3} + p_{i+2}|` and `|p_{i+1} + p_i|`), the slope
        /// `p_{i+1} + (f2 / (f1 + f2)) (p_{i+2} - p_{i+1})` where `f1 + f2 > 1e-9 max(f1 + f2)`, and the fill value
        /// `(p_{i+3} + p_i) / 2` elsewhere.
        template<bool Modified>
        struct AkimaSlopes {
            /// p_k for k = 0 .. n + 2: p_k = S_{k-2} for 2 <= k <= n, extrapolated beyond.
            template<class T>
            static T p(const Stencil<T>& s, std::size_t n, std::size_t k) noexcept {
                const auto at = [&s](std::size_t j) { return s.secant(j - 2); };
                if (k >= 2 && k <= n) {
                    return at(k);
                }
                if (k == 1) {
                    return 2.0 * at(2) - at(3);
                }
                if (k == 0) {
                    const T p1 = 2.0 * at(2) - at(3);
                    return 2.0 * p1 - at(2);
                }
                const T pn1 = 2.0 * at(n) - at(n - 1);
                if (k == n + 1) {
                    return pn1;
                }
                return 2.0 * pn1 - at(n);
            }

            template<class T>
            struct Weights {
                T f1, f2;
            };

            /// The weights of a knot from its four padded secants `p_i .. p_{i+3}`.
            template<class T>
            VX_INLINE static Weights<T> weights(const T& p0, const T& p1, const T& p2, const T& p3) noexcept {
                Weights<T> w{abs_of(p3 - p2), abs_of(p1 - p0)};
                if constexpr (Modified) {
                    w.f1 = w.f1 + 0.5 * abs_of(p3 + p2);
                    w.f2 = w.f2 + 0.5 * abs_of(p1 + p0);
                }
                return w;
            }

            /// The slope of a knot from its four padded secants.
            template<class T>
            VX_INLINE static T slope(const T& p0, const T& p1, const T& p2, const T& p3, double cut) noexcept {
                const Weights<T> w = weights(p0, p1, p2, p3);
                const T f12 = w.f1 + w.f2;
                const T inside = p1 + (w.f2 / f12) * (p2 - p1);
                const T fill = 0.5 * (p3 + p0);
                return pick(value_of(f12) > cut, inside, fill);
            }

            /// The slope of knot i from `p_at(k)`, the padded secants.
            template<class T, class P>
            VX_INLINE static T slope_at(const P& p_at, std::size_t i, double cut) noexcept {
                return slope<T>(p_at(i), p_at(i + 1), p_at(i + 2), p_at(i + 3), cut);
            }

            /// The knots whose padded secants are all secants: [lo, hi) (empty for n < 5).
            static std::size_t lo(std::size_t n) noexcept { return n < 2 ? n : 2; }
            static std::size_t hi(std::size_t n) noexcept { return n >= 5 ? n - 2 : lo(n); }

            /// `1e-9 max_i (f1 + f2)` (n >= 3). The maximum skips NaN as SciPy's does; four running maxima instead of
            /// one can only change the sign of a zero maximum, which no comparison `f12 > cut` sees.
            static double cut(const Stencil<double>& s, std::size_t n) noexcept {
                const auto general = [&](std::size_t k) { return p(s, n, k); };
                const auto inner = [&](std::size_t k) { return s.secant(k - 2); };
                const auto f12_at = [&](const auto& p_at, std::size_t i) {
                    const Weights<double> w = weights<double>(p_at(i), p_at(i + 1), p_at(i + 2), p_at(i + 3));
                    return w.f1 + w.f2;
                };
                double best[4] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
                const std::size_t a = lo(n), b = hi(n);
                for (std::size_t i = 0; i < a; ++i) {
                    const double f = f12_at(general, i);
                    best[0] = f > best[0] ? f : best[0];
                }
                for (std::size_t i = b; i < n; ++i) {
                    const double f = f12_at(general, i);
                    best[0] = f > best[0] ? f : best[0];
                }
                std::size_t i = a;
                for (; i + 4 <= b; i += 4) {
                    for (std::size_t j = 0; j < 4; ++j) {
                        const double f = f12_at(inner, i + j);
                        best[j] = f > best[j] ? f : best[j];
                    }
                }
                for (; i < b; ++i) {
                    const double f = f12_at(inner, i);
                    best[0] = f > best[0] ? f : best[0];
                }
                double fmax = best[0];
                for (std::size_t j = 1; j < 4; ++j) {
                    fmax = best[j] > fmax ? best[j] : fmax;
                }
                return 1.e-9 * fmax;
            }

            static void plain(std::span<const double> x, std::span<const double> y, std::span<const double> secants,
                              std::span<double> d) {
                const std::size_t n = x.size();
                const Stencil<double> s(x.data(), y.data(), secants.data());
                if (n <= 2) {
                    for (std::size_t i = 0; i < n; ++i) {
                        d[i] = n == 1 ? 0.0 : s.secant(0);
                    }
                    return;
                }
                const double c = cut(s, n);
                const auto general = [&](std::size_t k) { return p(s, n, k); };
                const auto inner = [&](std::size_t k) { return s.secant(k - 2); };
                const std::size_t a = lo(n), b = hi(n);
                for (std::size_t i = 0; i < a; ++i) {
                    d[i] = slope_at<double>(general, i, c);
                }
                double* out = d.data();
                for (std::size_t i = a; i < b; ++i) {
                    out[i] = slope_at<double>(inner, i, c);
                }
                for (std::size_t i = b; i < n; ++i) {
                    d[i] = slope_at<double>(general, i, c);
                }
            }

            static LinearSlopes state(const char* function, std::span<const double> x, std::span<const double> y,
                                      std::span<double> d) {
                check_slope_input(function, x, y.size(), d.size());
                const std::size_t n = x.size();
                const LinData data(x, y);
                LinearSlopes st(n, n);
                const double c = n <= 2 ? 0.0 : cut(data.plain(), n);
                const std::size_t a = lo(n), b = hi(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const Stencil<Lin> s = data.at(i);
                    Lin v;
                    if (n == 1) {
                        v = constant<Lin>(0.0);
                    } else if (n == 2) {
                        v = s.secant(0);
                    } else if (i >= a && i < b) {
                        v = slope_at<Lin>([&](std::size_t k) { return s.secant(k - 2); }, i, c);
                    } else {
                        v = slope_at<Lin>([&](std::size_t k) { return p(s, n, k); }, i, c);
                    }
                    d[i] = v.v;
                    st.rows().set(i, v);
                }
                return st;
            }
        };

    } // namespace detail

    /// SciPy's `Akima1DInterpolator(method="akima")`: Akima's (1970) local slopes, the weights the absolute
    /// differences of the neighbouring secants, two secants extrapolated linearly beyond each end; where both weights
    /// vanish (the slope is undefined), the mean of the outer secants. No overshoot on an outlier. QuantLib's `Akima`
    /// agrees inside but has its own end formulas; this rule follows SciPy. J: the branch taken (an absolute value at
    /// 0 takes the side >= 0). n = 1: slope 0; n = 2: the secant.
    class Akima : public SlopeRuleBase<Akima> {
      public:
        static constexpr std::size_t parameters = 0;
        using State = detail::LinearSlopes;
        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::AkimaSlopes<false>::state("vx::math::interp::Akima", x, y, d);
        }

      private:
        friend struct detail::RuleAccess;

        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double> secants,
                                 std::span<double>, std::span<double> d) const {
            detail::AkimaSlopes<false>::plain(x, y, secants, d);
        }
    };

    /// SciPy's `Akima1DInterpolator(method="makima")`, the modified Akima slopes (Matlab's `makima`): each weight adds
    /// half the absolute sum of its two secants, so flat runs and equal secants give no undefined slope and no
    /// overshoot. J: the branch taken. n = 1: slope 0; n = 2: the secant.
    class ModifiedAkima : public SlopeRuleBase<ModifiedAkima> {
      public:
        static constexpr std::size_t parameters = 0;
        using State = detail::LinearSlopes;
        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::AkimaSlopes<true>::state("vx::math::interp::ModifiedAkima", x, y, d);
        }

      private:
        friend struct detail::RuleAccess;

        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double> secants,
                                 std::span<double>, std::span<double> d) const {
            detail::AkimaSlopes<true>::plain(x, y, secants, d);
        }
    };

    // ---- Monotonicity filters -----------------------------------------------------------------------------------

    namespace detail {

        /// A filter's verdict on one slope: replaced or not, and the replacement.
        template<class T>
        struct Limited {
            bool replaced;
            T value;
        };

        /// The interior loop of `filter_plain` on its own (and on unaliased arrays), where GCC vectorizes it whatever
        /// the caller.
        template<class Filter>
        [[gnu::noinline]] void RuleAccess::filter_interior(const double* __restrict x, const double* __restrict y,
                                                           const double* __restrict secants, double* __restrict d,
                                                           std::size_t lo, std::size_t hi) noexcept {
            const Stencil<double> s(x, y, secants);
            for (std::size_t i = lo; i < hi; ++i) {
                const Limited<double> l = Filter::interior(s, i, d[i]);
                d[i] = pick(l.replaced, l.value, d[i]);
            }
        }

        /// The two paths of a filter over a base rule. `Filter::limit(s, i, n, t)` judges the base slope t at any knot
        /// i, `Filter::interior(s, i, t)` at a knot with two neighbours on each side (2 <= i < n - 2), without a test
        /// on i, so the plain loop over those knots vectorizes; both take either number type.
        template<class Filter, class Base>
        void filter_plain(const Base& base, std::span<const double> x, std::span<const double> y,
                          std::span<const double> secants, std::span<double> work, std::span<double> d) {
            RuleAccess::slopes_from_secants(base, x, y, secants, work, d);
            const std::size_t n = x.size();
            if (n < 2) {
                return;
            }
            const Stencil<double> s(x.data(), y.data(), secants.data());
            const auto at = [&](std::size_t i) {
                const Limited<double> l = RuleAccess::limit<Filter>(s, i, n, d[i]);
                d[i] = pick(l.replaced, l.value, d[i]);
            };
            if (n < 5) {
                for (std::size_t i = 0; i < n; ++i) {
                    at(i);
                }
                return;
            }
            at(0);
            at(1);
            RuleAccess::filter_interior<Filter>(x.data(), y.data(), secants.data(), d.data(), 2, n - 2);
            at(n - 2);
            at(n - 1);
        }

        /// The state: the base rule's, and at each knot the filter judged in doubles (the plain path's arithmetic);
        /// only a replaced slope is judged again in `Lin`, which takes the same branches and gives the same value
        /// with its gradient.
        template<class Filter, class Base>
        FilteredSlopes<typename Base::State> filter_state(const Base& base, std::span<const double> x,
                                                          std::span<const double> y, std::span<double> d) {
            FilteredSlopes<typename Base::State> st(base.fit_slopes(x, y, d), x.size());
            const std::size_t n = x.size();
            if (n < 2) {
                return st;
            }
            const LinData data(x, y);
            const Stencil<double> plain = data.plain();
            for (std::size_t i = 0; i < n; ++i) {
                if (RuleAccess::limit<Filter>(plain, i, n, d[i]).replaced) {
                    const Limited<Lin> l = RuleAccess::limit<Filter>(data.at(i), i, n, d[i]);
                    assert(l.replaced);
                    d[i] = l.value.v;
                    st.replace(i, l.value);
                }
            }
            return st;
        }

    } // namespace detail

    /// Hyman's (1983) monotonicity filter on the slopes of a base rule (Vector's `MonotoneCubic` is
    /// `Hyman<SecantMean>`): where the two secants around a knot have the same sign s, the slope is limited to
    /// `s min(max(0, s d), 3 min(|S_{i-1}|, |S_i|))`; where they differ in sign or one is 0 (a local extremum or a flat
    /// run) the slope is 0; at an end, with the end secant S, `d` is kept if `d S > 0` and `|d| <= 3 |S|`, set to `3 S`
    /// if larger, and to 0 otherwise. With these slopes the curve is monotone on every interval where the data is.
    ///
    /// J is exact: a kept slope has the base rule's row, a clipped one the row of `3 S_{i-1}` or `3 S_i` (whichever
    /// is smaller in magnitude, the left one on a tie), a zeroed one 0. Vector froze the clip factor instead
    /// (docs/interpolation_design.md section 1, defect 2). Vector's filter also keeps a clipped slope of the wrong sign
    /// (a base slope opposite to the secants), which this one sets to 0; with `SecantMean` that never happens.
    template<class Base = SecantMean>
    class Hyman : public SlopeRuleBase<Hyman<Base>> {
      public:
        static constexpr std::size_t parameters = Base::parameters;
        using State = detail::FilteredSlopes<typename Base::State>;
        Base base{};

        Hyman() = default;
        explicit Hyman(Base b) : base(std::move(b)) {}

        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::filter_state<Hyman>(base, x, y, d);
        }

      private:
        friend struct detail::RuleAccess;

        /// The verdict on the base slope t at knot i.
        template<class T>
        static detail::Limited<T> limit(const detail::Stencil<T>& s, std::size_t i, std::size_t n, double t) noexcept {
            using namespace detail;
            if (i == 0 || i == n - 1) {
                const T m = s.secant(i == 0 ? 0 : n - 2);
                const bool zero = !(t * value_of(m) > 0.0);
                const bool clip = std::abs(t) > 3.0 * std::abs(value_of(m));
                return {zero || clip, pick(zero, constant<T>(0.0), 3.0 * m)};
            }
            return interior(s, i, t);
        }
        /// The verdict at an interior knot (0 < i < n - 1).
        template<class T>
        static detail::Limited<T> interior(const detail::Stencil<T>& s, std::size_t i, double t) noexcept {
            using namespace detail;
            const T ml = s.secant(i - 1), mr = s.secant(i);
            const double l = value_of(ml), r = value_of(mr);
            const bool zero = !(l * r > 0.0) | !(t * l > 0.0);
            const T small = pick(std::abs(r) < std::abs(l), mr, ml);
            const bool clip = std::abs(t) > 3.0 * std::abs(value_of(small));
            return {zero || clip, pick(zero, constant<T>(0.0), 3.0 * small)};
        }
        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double> secants,
                                 std::span<double> work, std::span<double> d) const {
            detail::filter_plain<Hyman>(base, x, y, secants, work, d);
        }
    };

    /// The extended monotonicity filter of Dougherty, Edelman and Hyman (1989, Math. Comp. 52), as QuantLib applies it
    /// with `monotonic = true` (`cubicinterpolation.hpp`): at an interior knot, with the parabolic slope
    /// `pm = (S_{i-1} h_i + S_i h_{i-1}) / (h_{i-1} + h_i)`, the bound is `M = 3 min(|S_{i-1}|, |S_i|, |pm|)`, raised
    /// to `1.5 min(|pm|, |pd|)` (or `|pu|`) where the secants are locally monotone on the left (right) and the
    /// parabolic slope `pd` (`pu`) of the neighbouring knot agrees with pm; the slope is `sign(d) min(|d|, M)` if `d pm
    /// > 0`, else 0. The ends are filtered as in `Hyman`. Unlike `Hyman`, a local extremum keeps a (limited) slope.
    /// QuantLib's `MonotonicCubicNaturalSpline` is `HymanExtended<NaturalSpline>`, `MonotonicParabolic` is
    /// `HymanExtended<Bessel>`, `FritschButlandCubic` is `HymanExtended<QuantLibFritschButland>`.
    ///
    /// J: a kept slope has the base row, a limited one the row of whichever candidate set M (`std::min` and
    /// `std::max` as QuantLib writes them: a tie keeps the first), a zeroed one 0.
    template<class Base = Bessel>
    class HymanExtended : public SlopeRuleBase<HymanExtended<Base>> {
      public:
        static constexpr std::size_t parameters = Base::parameters;
        using State = detail::FilteredSlopes<typename Base::State>;
        Base base{};

        HymanExtended() = default;
        explicit HymanExtended(Base b) : base(std::move(b)) {}

        State fit_slopes(std::span<const double> x, std::span<const double> y, std::span<double> d) const {
            return detail::filter_state<HymanExtended>(base, x, y, d);
        }

      private:
        friend struct detail::RuleAccess;

        /// The verdict on the base slope t at knot i.
        template<class T>
        static detail::Limited<T> limit(const detail::Stencil<T>& s, std::size_t i, std::size_t n, double t) noexcept {
            using namespace detail;
            if (i == 0 || i == n - 1) {
                const T m = s.secant(i == 0 ? 0 : n - 2);
                const bool zero = !(t * value_of(m) > 0.0);
                const bool clip = std::abs(3.0 * value_of(m)) < std::abs(t);
                return {zero || clip, pick(zero, constant<T>(0.0), (t / std::abs(t)) * abs_of(3.0 * m))};
            }
            const bool down = i > 1, up = i < n - 2;
            if (down && up) {
                return judge<T, true, true>(s, i, t);
            }
            if (down) {
                return judge<T, true, false>(s, i, t);
            }
            if (up) {
                return judge<T, false, true>(s, i, t);
            }
            return judge<T, false, false>(s, i, t);
        }
        /// The verdict at a knot with two neighbours on each side (2 <= i < n - 2).
        template<class T>
        static detail::Limited<T> interior(const detail::Stencil<T>& s, std::size_t i, double t) noexcept {
            return judge<T, true, true>(s, i, t);
        }
        void slopes_from_secants(std::span<const double> x, std::span<const double> y, std::span<const double> secants,
                                 std::span<double> work, std::span<double> d) const {
            detail::filter_plain<HymanExtended>(base, x, y, secants, work, d);
        }

        /// The interior verdict; `Down` (`Up`): the knot has a second neighbour on the left (right), so the bound may
        /// be raised from that side.
        template<class T, bool Down, bool Up>
        static detail::Limited<T> judge(const detail::Stencil<T>& s, std::size_t i, double t) noexcept {
            using namespace detail;
            const T sl = s.secant(i - 1), sr = s.secant(i);
            const double hl = s.h(i - 1), hr = s.h(i);
            const T pm = (sl * hr + sr * hl) / (hl + hr);
            T bound = 3.0 * min_of(min_of(abs_of(sl), abs_of(sr)), abs_of(pm));
            const double vl = value_of(sl), vr = value_of(sr), vm = value_of(pm);
            if constexpr (Down) {
                const T sll = s.secant(i - 2);
                const double hll = s.h(i - 2);
                const T pd = (sl * (2.0 * hl + hll) - sll * hl) / (hll + hl);
                const double vll = value_of(sll);
                const bool raise = ((vl - vll) * (vr - vl) > 0.0) & (vm * value_of(pd) > 0.0) & (vm * (vl - vll) > 0.0);
                bound = pick(raise, max_of(bound, 1.5 * min_of(abs_of(pm), abs_of(pd))), bound);
            }
            if constexpr (Up) {
                const T srr = s.secant(i + 1);
                const double hrr = s.h(i + 1);
                const T pu = (sr * (2.0 * hr + hrr) - srr * hr) / (hr + hrr);
                const double vrr = value_of(srr);
                const bool raise = ((vr - vl) * (vrr - vr) > 0.0) & (vm * value_of(pu) > 0.0) & (-vm * (vr - vl) > 0.0);
                bound = pick(raise, max_of(bound, 1.5 * min_of(abs_of(pm), abs_of(pu))), bound);
            }
            const bool zero = !(t * vm > 0.0);
            const bool clip = value_of(bound) < std::abs(t);
            return {zero || clip, pick(zero, constant<T>(0.0), (t / std::abs(t)) * bound)};
        }
    };

    /// What `fit_cubic` needs of a slope rule.
    template<class R>
    concept SlopeRule = requires(const R& r, std::span<const double> x, std::span<const double> y, std::span<double> d,
                                 std::span<const double> dbar, std::span<double> ybar, std::span<double> pbar,
                                 std::span<const double> dp, const typename R::State& st) {
        { R::parameters } -> std::convertible_to<std::size_t>;
        { r.fit_slopes(x, y, d) } -> std::same_as<typename R::State>;
        r.slopes(x, y, d);
        requires std::derived_from<R, SlopeRuleBase<R>>;
        r.slopes_adjoint(x, y, dbar, ybar);
        r.slopes_tangent(x, y, dbar, d);
        st.adjoint(dbar, ybar, pbar);
        st.tangent(dbar, dp, d);
    };

} // namespace math::interp
VX_TARGET_END
