#pragma once

/// The least-squares natural cubic spline on given knots, with a roughness penalty: the curve f, a natural cubic spline
/// whose knots t_0 < ... < t_{K-1} are those of an axis (straight lines beyond the end knots), that minimises
///
///     sum_i (f(x_i) - y_i)^2 + roughness * integral_{t_0}^{t_{K-1}} f''(x)^2 dx
///
/// over the observations (x_i, y_i), evaluated as a `Curve<A, 3>`. Roughness 0 is the plain least-squares fit (the
/// regression of Vector's `NaturalCubicBSpline` without its ridge); a larger roughness pulls the curve toward the
/// straight-line regression of the observations, which it reaches as the roughness grows without bound (a line has
/// no curvature). With K = 1 or 2 knots the spline is that line.
///
/// The basis is the cubic B-splines on the knots (the end knots repeated four times), with the natural end conditions
/// f''(t_0) = f''(t_{K-1}) = 0 written into the first and last B-spline coefficients, which leaves K coefficients
/// (`coefficients()`; 2, the value and the slope at the knot, when K = 1). An observation meets at most 4 consecutive
/// basis functions (beyond the end knots, the spline's straight line: the value and slope of the basis at the end
/// knot), so the normal equations
///
///     (M^T M + roughness * Omega) c = M^T y,   M_ij = basis j at x_i,   Omega_jl = integral B_j'' B_l''
///
/// are banded (bandwidth 3), and are solved by a banded Cholesky factorization, kept for the adjoint. The B-splines
/// are evaluated by de Boor's recurrence (de Boor, A Practical Guide to Splines, BSPLVB, with the derivatives from the
/// lower-degree values), which only adds positive terms for the values. Omega is exact: the second derivatives are
/// linear on each cell, so each cell adds `h/6 (2 a a^T + a b^T + b a^T + 2 b b^T)` with a, b the second derivatives
/// of the basis at its two ends. The curve holds the spline's value and slope at each knot (the basis there) as a
/// cubic Hermite curve: inside the knots it is the same cubic, to rounding; the default tails, `Extrap::linear`, are
/// the spline's own straight lines.
///
/// Accuracy (tests/vx/test_interp_slopes.cpp, against the same fit in long double, up to 12 knots and 40
/// observations): a few ulp of the cell's scale, where the former basis (Vector's `1, x, x F1 - F2` and its dense
/// normal equations) lost up to 5169 ulp.
///
/// The fit is linear in the observed values y, so it has the two-stage adjoint and the tangent of every fit:
///
///     fit.adjoint(acc, ybar)   // ybar (one per observation) += M G^-1 [E^T vbar + E'^T sbar]
///     fit.tangent(dy)          // the curve of the fit of dy
///
/// where G is the matrix of the normal equations, (vbar, sbar) are the adjoints of the knot values and slopes from the
/// Hermite stage and E, E' the basis and its derivative at the knots. The abscissae x, the knots and the roughness are
/// constants of the fit: there is no derivative with respect to them.
///
/// Cost: the fit is O(N log K + K) for N observations and K knots (one cell search per observation, O(1) on a uniform
/// axis, then O(1) work per observation and per knot); `adjoint` and `tangent` are O(N + K).
///
/// Errors: `array.size_mismatch` when x and y differ in length (or `ybar`, `dy` are not N long), `argument.invalid`
/// for a roughness that is negative or not finite, an observation that is not finite, fewer observations than
/// coefficients with roughness 0, or normal equations that are not positive definite (too few distinct abscissae for
/// the knots, e.g. a stretch of the spline with no observation to pin it, or fewer than 2 distinct abscissae; or a
/// roughness so large that the observations are lost in rounding beside the penalty, whose size on a cell of width h is
/// `roughness / h^3`).

#include "vx/base/error.hpp"
#include "vx/math/interp/axis.hpp"
#include "vx/math/interp/curve.hpp"
#include "vx/math/interp/fit.hpp"
#include "vx/simd/real.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math::interp {

    namespace detail {

        /// A row of the basis: the weights `w[0..width)` of the coefficients `start .. start + width`.
        struct BasisRow {
            std::size_t start;
            double w[4];
        };

        /// The natural cubic B-splines on K knots (K >= 1; K = 1: the line `c0 + c1 (x - t_0)`).
        class NaturalBSplines {
          public:
            template<Axis A>
            explicit NaturalBSplines(const A& axis) : k_(axis.size()) {
                t_.resize(k_);
                for (std::size_t i = 0; i < k_; ++i) {
                    t_[i] = axis.knot(i);
                }
                if (k_ < 2) {
                    return;
                }
                // Per cell, the reciprocals of the six knot spans the recurrence divides by (each at least the cell's
                // width, so positive).
                inv_.resize(6 * (k_ - 1));
                for (std::size_t j = 0; j + 1 < k_; ++j) {
                    const double k0 = knot(j, 0), k1 = knot(j, 1), k2 = knot(j, 2), k3 = knot(j, 3), k4 = knot(j, 4),
                                 k5 = knot(j, 5);
                    double* r = inv_.data() + 6 * j;
                    r[0] = 1.0 / (k3 - k2);
                    r[1] = 1.0 / (k3 - k1);
                    r[2] = 1.0 / (k4 - k2);
                    r[3] = 1.0 / (k3 - k0);
                    r[4] = 1.0 / (k4 - k1);
                    r[5] = 1.0 / (k5 - k2);
                }
                // The spans of the derivative of the series: f' has the coefficients 3 (c_i - c_{i-1}) / (tau_{i+3} -
                // tau_i), f'' at knot j the coefficient 2 (d_{j+2} - d_{j+1}) / (tau_{j+4} - tau_{j+2}) of the hats
                // (tau_i = t_{i-3}, the end knots repeated).
                inv3_.assign(k_ + 2, 0.0);
                inv2_.assign(k_ + 2, 0.0);
                for (std::size_t i = 1; i < k_ + 2; ++i) {
                    inv3_[i] = 1.0 / (tau(i + 3) - tau(i));
                }
                for (std::size_t i = 2; i < k_ + 2; ++i) {
                    inv2_[i] = 1.0 / (tau(i + 2) - tau(i));
                }
                // f''(t_0) = 0 gives c_0 = (1 + a) c_1 - a c_2 with a = (t_1 - t_0) / (t_2 - t_0) (t_1 when K = 2), and
                // the mirror at the right end.
                a_ = (t_[1] - t_[0]) / (t_[std::min<std::size_t>(2, k_ - 1)] - t_[0]);
                b_ = (t_[k_ - 1] - t_[k_ - 2]) / (t_[k_ - 1] - t_[k_ >= 3 ? k_ - 3 : 0]);
            }

            /// The number of coefficients: K, or 2 when K = 1.
            [[nodiscard]] std::size_t size() const noexcept { return k_ < 2 ? 2 : k_; }
            /// The width of a row: min(size, 4).
            [[nodiscard]] std::size_t width() const noexcept { return std::min<std::size_t>(size(), 4); }
            [[nodiscard]] std::size_t knots() const noexcept { return k_; }
            [[nodiscard]] double knot(std::size_t i) const noexcept { return t_[i]; }

            /// The value of the basis at x (and, if asked, its first and second derivatives) in cell j (0 <= j <=
            /// K - 2, `t_j <= x <= t_{j+1}`; a little outside is the same polynomial). K >= 2.
            void in_cell(std::size_t j, double x, BasisRow& v, BasisRow* d1 = nullptr,
                         BasisRow* d2 = nullptr) const noexcept {
                // Away from the ends (2 <= j <= K - 4) the six knots are t_{j-2} .. t_{j+3} as they are and the four
                // B-splines are coefficients j - 1 .. j + 2 themselves: the same arithmetic without the clamping and
                // the end conditions.
                const bool inner = j >= 2 && j + 4 <= k_;
                double kn[6];
                if (inner) {
                    for (std::size_t m = 0; m < 6; ++m) {
                        kn[m] = t_[j - 2 + m];
                    }
                } else {
                    for (std::size_t m = 0; m < 6; ++m) {
                        kn[m] = knot(j, m);
                    }
                }
                const double k0 = kn[0], k1 = kn[1], k2 = kn[2], k3 = kn[3], k4 = kn[4], k5 = kn[5];
                const double* r = inv_.data() + 6 * j;
                const double u = x - k2, w = k3 - x;
                // Degree 1, 2, 3 (de Boor's recurrence): N1 = (w, u) / h; the A, B, C are N / span.
                const double a = (w * r[0]) * r[1];
                const double b = (u * r[0]) * r[2];
                const double n20 = w * a;
                const double n21 = fma(x - k1, a, (k4 - x) * b);
                const double n22 = u * b;
                const double c0 = n20 * r[3], c1 = n21 * r[4], c2 = n22 * r[5];
                double c[4];
                c[0] = w * c0;
                c[1] = fma(x - k0, c0, (k4 - x) * c1);
                c[2] = fma(x - k1, c1, (k5 - x) * c2);
                c[3] = u * c2;
                to_coefficients(j, c, v);
                if (d1 != nullptr) {
                    const double e[4] = {-3.0 * c0, 3.0 * (c0 - c1), 3.0 * (c1 - c2), 3.0 * c2};
                    to_coefficients(j, e, *d1);
                }
                if (d2 != nullptr) {
                    // The degree-2 derivatives (-2 a, 2 a - 2 b, 2 b), each over its span, differenced again.
                    const double g0 = -2.0 * a * r[3], g1 = 2.0 * (a - b) * r[4], g2 = 2.0 * b * r[5];
                    const double e[4] = {-3.0 * g0, 3.0 * (g0 - g1), 3.0 * (g1 - g2), 3.0 * g2};
                    to_coefficients(j, e, *d2);
                }
            }

            /// The value and the slope of the spline's function at any x (beyond the end knots, its straight line).
            void at(double x, std::size_t cell, BasisRow& v, BasisRow* d1 = nullptr) const noexcept {
                if (k_ < 2) {
                    v.start = 0;
                    v.w[0] = 1.0;
                    v.w[1] = x - t_[0];
                    v.w[2] = v.w[3] = 0.0;
                    if (d1 != nullptr) {
                        *d1 = {0, {0.0, 1.0, 0.0, 0.0}};
                    }
                    return;
                }
                // `cell` is the axis's: 0 left of t_0, K right of t_{K-1}, k in [t_{k-1}, t_k].
                if (cell == 0 || cell >= k_) {
                    const bool left = cell == 0;
                    const double e = left ? t_[0] : t_[k_ - 1];
                    BasisRow s{};
                    in_cell(left ? 0 : k_ - 2, e, v, &s);
                    const double dx = x - e;
                    for (std::size_t m = 0; m < 4; ++m) {
                        v.w[m] = fma(dx, s.w[m], v.w[m]);
                    }
                    if (d1 != nullptr) {
                        *d1 = s;
                    }
                    return;
                }
                in_cell(cell - 1, x, v, d1);
            }

            /// The value and the slope at knot i.
            void at_knot(std::size_t i, BasisRow& v, BasisRow& d1) const noexcept {
                if (k_ < 2) {
                    v = {0, {1.0, 0.0, 0.0, 0.0}};
                    d1 = {0, {0.0, 1.0, 0.0, 0.0}};
                    return;
                }
                in_cell(i + 1 < k_ ? i : k_ - 2, t_[i], v, &d1);
            }

            /// `g -= roughness Omega c`, written `D^T W D c`: D c the second derivatives at the knots from the
            /// differences of the coefficients (de Boor's derivative of a B-spline series), W the Gram matrix of the
            /// hats they weigh (`integral f''^2 = M^T W M`). For coefficients near a straight line the differences are
            /// small and exact to their own size, so this is accurate where the assembled Omega, whose rounding no
            /// longer annihilates lines, is not: the step of the corrected semi-normal equations depends on it. K >= 2.
            void subtract_penalty(const double* p, double roughness, double* g) const {
                const std::size_t n = k_ + 2;
                std::vector<double> c(n), d(n, 0.0), m(k_), wm(k_);
                for (std::size_t i = 1; i <= k_; ++i) {
                    c[i] = p[i - 1];
                }
                c[0] = fma(-a_, p[1] - p[0], p[0]);
                c[k_ + 1] = fma(b_, p[k_ - 1] - p[k_ - 2], p[k_ - 1]);
                for (std::size_t i = 1; i < n; ++i) {
                    d[i] = 3.0 * (c[i] - c[i - 1]) * inv3_[i];
                }
                for (std::size_t j = 0; j < k_; ++j) {
                    m[j] = 2.0 * (d[j + 2] - d[j + 1]) * inv2_[j + 2];
                }
                for (std::size_t j = 0; j < k_; ++j) { // W M, scaled by the roughness
                    const double hl = j > 0 ? t_[j] - t_[j - 1] : 0.0;
                    const double hr = j + 1 < k_ ? t_[j + 1] - t_[j] : 0.0;
                    double v = (hl + hr) / 3.0 * m[j];
                    if (j > 0) {
                        v = fma(hl / 6.0, m[j - 1], v);
                    }
                    if (j + 1 < k_) {
                        v = fma(hr / 6.0, m[j + 1], v);
                    }
                    wm[j] = roughness * v;
                }
                // D^T: the transposes of the two differences and of the end conditions.
                std::fill(d.begin(), d.end(), 0.0);
                for (std::size_t j = 0; j < k_; ++j) {
                    const double e = 2.0 * wm[j] * inv2_[j + 2];
                    d[j + 2] += e;
                    d[j + 1] -= e;
                }
                std::fill(c.begin(), c.end(), 0.0);
                for (std::size_t i = 1; i < n; ++i) {
                    const double e = 3.0 * d[i] * inv3_[i];
                    c[i] += e;
                    c[i - 1] -= e;
                }
                for (std::size_t i = 1; i <= k_; ++i) {
                    g[i - 1] -= c[i];
                }
                g[0] -= (1.0 + a_) * c[0];
                g[1] -= -a_ * c[0];
                g[k_ - 1] -= (1.0 + b_) * c[k_ + 1];
                g[k_ - 2] -= -b_ * c[k_ + 1];
            }

          private:
            /// The clamped knot vector: tau_i = t_{i-3}, the end knots repeated.
            [[nodiscard]] double tau(std::size_t i) const noexcept { return t_[std::min(i >= 3 ? i - 3 : 0, k_ - 1)]; }

            /// Knot m of the six around cell j: t_{j - 2 + m}, the end knots repeated.
            [[nodiscard]] double knot(std::size_t j, std::size_t m) const noexcept {
                const std::ptrdiff_t i = static_cast<std::ptrdiff_t>(j) - 2 + static_cast<std::ptrdiff_t>(m);
                return t_[static_cast<std::size_t>(
                    std::clamp<std::ptrdiff_t>(i, 0, static_cast<std::ptrdiff_t>(k_) - 1))];
            }

            /// The weights `c` of the B-splines j .. j + 3 (of K + 2) as weights of the K natural coefficients.
            void to_coefficients(std::size_t j, const double* c, BasisRow& out) const noexcept {
                if (j >= 1 && j + 3 <= k_) { // coefficients j - 1 .. j + 2, no end condition among them
                    out.start = j - 1;
                    for (std::size_t q = 0; q < 4; ++q) {
                        out.w[q] = c[q];
                    }
                    return;
                }
                const std::size_t wd = width();
                const std::size_t s = std::min(j == 0 ? 0 : j - 1, k_ - wd);
                out.start = s;
                out.w[0] = out.w[1] = out.w[2] = out.w[3] = 0.0;
                for (std::size_t q = 0; q < 4; ++q) {
                    const std::size_t ci = j + q;
                    if (ci == 0) {
                        out.w[0] = fma(1.0 + a_, c[q], out.w[0]);
                        out.w[1] = fma(-a_, c[q], out.w[1]);
                    } else if (ci == k_ + 1) {
                        out.w[k_ - 1 - s] = fma(1.0 + b_, c[q], out.w[k_ - 1 - s]);
                        out.w[k_ - 2 - s] = fma(-b_, c[q], out.w[k_ - 2 - s]);
                    } else {
                        out.w[ci - 1 - s] += c[q];
                    }
                }
            }

            std::size_t k_;
            std::vector<double> t_, inv_, inv3_, inv2_;
            double a_ = 0.0, b_ = 0.0;
        };

        /// A symmetric positive definite band matrix of half-bandwidth 3, n x n, and its Cholesky factor in place:
        /// `band[4 i + m]` is entry (i, i - m).
        class Band4 {
          public:
            explicit Band4(std::size_t n) : n_(n), a_(4 * n, 0.0), inv_(n, 0.0) {}

            [[nodiscard]] std::size_t size() const noexcept { return n_; }

            /// `A += s v v^T` for the row v (`width` weights from `v.start`).
            void add_outer(const BasisRow& v, std::size_t width, double s = 1.0) noexcept {
                for (std::size_t p = 0; p < width; ++p) {
                    const double sp = s * v.w[p];
                    double* row = a_.data() + 4 * (v.start + p);
                    for (std::size_t q = 0; q <= p; ++q) {
                        row[p - q] = fma(sp, v.w[q], row[p - q]);
                    }
                }
            }

            /// The factor `A = L L^T` in place; false (the factor partial) as soon as a pivot is not above `1e-14`
            /// times the largest diagonal entry (`cholesky_strict`'s rule) or is NaN.
            [[nodiscard]] bool factor() noexcept {
                double max_diag = 0.0;
                for (std::size_t i = 0; i < n_; ++i) {
                    max_diag = std::max(max_diag, a_[4 * i]);
                }
                const double min_pivot = 1e-14 * max_diag;
                for (std::size_t i = 0; i < n_; ++i) {
                    double* li = a_.data() + 4 * i;
                    const std::size_t lo = i >= 3 ? i - 3 : 0;
                    for (std::size_t j = lo; j < i; ++j) {
                        const double* lj = a_.data() + 4 * j;
                        double s = li[i - j];
                        for (std::size_t k = lo; k < j; ++k) {
                            s = fma(-li[i - k], lj[j - k], s);
                        }
                        li[i - j] = s * inv_[j];
                    }
                    double s = li[0];
                    for (std::size_t k = lo; k < i; ++k) {
                        s = fma(-li[i - k], li[i - k], s);
                    }
                    if (!(s > min_pivot)) {
                        return false;
                    }
                    li[0] = std::sqrt(s);
                    inv_[i] = 1.0 / li[0];
                }
                return true;
            }

            /// `x = A^-1 x` from the factor (the products by the reciprocal pivots: no division in the two chains).
            void solve(double* x) const noexcept {
                for (std::size_t i = 0; i < n_; ++i) {
                    const double* li = a_.data() + 4 * i;
                    double s = x[i];
                    for (std::size_t k = i >= 3 ? i - 3 : 0; k < i; ++k) {
                        s = fma(-li[i - k], x[k], s);
                    }
                    x[i] = s * inv_[i];
                }
                for (std::size_t i = n_; i-- > 0;) {
                    double s = x[i];
                    for (std::size_t k = i + 1; k < std::min(n_, i + 4); ++k) {
                        s = fma(-a_[4 * k + (k - i)], x[k], s);
                    }
                    x[i] = s * inv_[i];
                }
            }

          private:
            std::size_t n_;
            std::vector<double> a_, inv_; ///< the band, then the factor; the reciprocals of its diagonal
        };

        [[nodiscard]] inline double dot(const BasisRow& r, std::size_t width, const double* c) noexcept {
            double s = 0.0;
            for (std::size_t m = 0; m < width; ++m) {
                s = fma(r.w[m], c[r.start + m], s);
            }
            return s;
        }

    } // namespace detail

    /// A least-squares natural cubic spline on the knots of an axis, and its maps in the observed values.
    template<Axis A>
    class LeastSquaresFit : public FitBase<A, 3> {
        using Base = FitBase<A, 3>;

      public:
        using Base::curve;
        using Base::tails;

        LeastSquaresFit(A axis, std::span<const double> x, std::span<const double> y, double roughness = 0.0,
                        Tails tails = {Extrap::linear, Extrap::linear})
            : LeastSquaresFit(Parts::make(axis, x, y, roughness, tails), std::move(axis), x, roughness, tails) {}

        /// The K coefficients of the natural B-splines (2 when K = 1: the value and the slope at the knot).
        [[nodiscard]] std::span<const double> coefficients() const noexcept { return c_; }
        /// The observation abscissae x.
        [[nodiscard]] std::span<const double> observations() const noexcept { return x_; }
        [[nodiscard]] double roughness() const noexcept { return roughness_; }

        /// Stage 2: `ybar += J^T cbar` (`ybar` one per observation), with `cbar` the buffer of stage 1.
        void adjoint(const NodeAdjoint& acc, std::span<double> ybar) const {
            const std::size_t k = curve().size();
            const std::size_t nx = x_.size();
            detail::check_adjoint("vx::math::interp::LeastSquaresFit::adjoint", acc, k + 1, 3);
            detail::check_data("vx::math::interp::LeastSquaresFit::adjoint", nx, ybar.size());
            std::vector<double> vbar(k, 0.0), sbar(k, 0.0);
            detail::hermite_pullback(curve().axis(), tails(), acc.data(), vbar.data(), sbar.data());
            const std::size_t wd = basis_.width();
            std::vector<double> g(basis_.size(), 0.0);
            for (std::size_t i = 0; i < k; ++i) {
                detail::BasisRow v{}, s{};
                basis_.at_knot(i, v, s);
                for (std::size_t m = 0; m < wd; ++m) {
                    g[v.start + m] = fma(v.w[m], vbar[i], fma(s.w[m], sbar[i], g[v.start + m]));
                }
            }
            factor_.solve(g.data());
            for (std::size_t i = 0; i < nx; ++i) {
                ybar[i] += detail::dot(rows_[i], wd, g.data());
            }
        }

        /// The curve of the fit of the perturbation `dy` of the observed values.
        [[nodiscard]] Curve<A, 3> tangent(std::span<const double> dy) const {
            detail::check_data("vx::math::interp::LeastSquaresFit::tangent", x_.size(), dy.size());
            const std::vector<double> c = solve(basis_, factor_, roughness_, rows_, dy);
            return this->template on_axis<3>(coefficients_of(curve().axis(), basis_, c, tails()));
        }

      private:
        /// The coefficients of the fit of y: the normal equations solved by the factor, then one step of the corrected
        /// semi-normal equations (Bjorck, Numerical Methods for Least Squares Problems, 2.5.4): `c += G^-1 (M^T (y -
        /// M c) - roughness Omega c)`. The residual y - M c is formed first, so the step recovers most of what the
        /// normal equations lose to their squared condition number (with a large roughness, the line that the penalty
        /// leaves free is pinned by M^T M alone, small beside the penalty).
        static std::vector<double> solve(const detail::NaturalBSplines& basis, const detail::Band4& factor,
                                         double roughness, const std::vector<detail::BasisRow>& rows,
                                         std::span<const double> y) {
            const std::size_t wd = basis.width();
            std::vector<double> c = normal_rhs(basis, rows, y);
            factor.solve(c.data());
            std::vector<double> g(c.size(), 0.0);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const double r = y[i] - detail::dot(rows[i], wd, c.data());
                for (std::size_t m = 0; m < wd; ++m) {
                    g[rows[i].start + m] = fma(r, rows[i].w[m], g[rows[i].start + m]);
                }
            }
            if (roughness > 0.0 && basis.knots() >= 2) {
                basis.subtract_penalty(c.data(), roughness, g.data());
            }
            factor.solve(g.data());
            for (std::size_t j = 0; j < c.size(); ++j) {
                c[j] += g[j];
            }
            return c;
        }

        /// `M^T y`, one observation after the other.
        static std::vector<double> normal_rhs(const detail::NaturalBSplines& basis,
                                              const std::vector<detail::BasisRow>& rows, std::span<const double> y) {
            const std::size_t wd = basis.width();
            std::vector<double> r(basis.size(), 0.0);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                for (std::size_t m = 0; m < wd; ++m) {
                    r[rows[i].start + m] = fma(y[i], rows[i].w[m], r[rows[i].start + m]);
                }
            }
            return r;
        }

        /// The Hermite coefficients of the spline with coefficients `c`: its value and slope at each knot.
        static std::vector<double> coefficients_of(const A& axis, const detail::NaturalBSplines& basis,
                                                   std::span<const double> c, const Tails& tails) {
            const std::size_t k = axis.size();
            const std::size_t wd = basis.width();
            std::vector<double> v(k), s(k);
            for (std::size_t i = 0; i < k; ++i) {
                detail::BasisRow rv{}, rs{};
                basis.at_knot(i, rv, rs);
                v[i] = detail::dot(rv, wd, c.data());
                s[i] = detail::dot(rs, wd, c.data());
            }
            return detail::hermite_coefficients(axis, v, s, tails);
        }

        struct Parts {
            detail::NaturalBSplines basis;
            detail::Band4 factor;
            std::vector<detail::BasisRow> rows;
            std::vector<double> c, coefficients;

            static Parts make(const A& axis, std::span<const double> x, std::span<const double> y, double roughness,
                              const Tails& tails) {
                const char* function = "vx::math::interp::fit_least_squares";
                if (x.size() != y.size()) {
                    errors::throw_size_mismatch(function, x.size(), y.size());
                }
                if (!(std::isfinite(roughness) && roughness >= 0.0)) {
                    errors::throw_invalid(function, "the roughness must be finite and not negative");
                }
                for (std::size_t i = 0; i < x.size(); ++i) {
                    if (!(std::isfinite(x[i]) && std::isfinite(y[i]))) {
                        errors::throw_invalid(function, "the observations must be finite", i);
                    }
                }
                detail::NaturalBSplines basis(axis);
                const std::size_t nc = basis.size();
                const std::size_t wd = basis.width();
                const std::size_t nx = x.size();
                if (nx < nc && roughness <= 0.0) {
                    errors::throw_invalid(function,
                                          "fewer observations than coefficients: the fit needs a positive roughness");
                }
                Parts p{std::move(basis), detail::Band4(nc), std::vector<detail::BasisRow>(nx), {}, {}};
                for (std::size_t i = 0; i < nx; ++i) {
                    const auto cell = static_cast<std::size_t>(axis.locate(x[i]).k);
                    p.basis.at(x[i], cell, p.rows[i]);
                    p.factor.add_outer(p.rows[i], wd);
                }
                const std::size_t k = axis.size();
                if (roughness > 0.0 && k >= 2) {
                    // The penalty cell by cell: f'' is linear on a cell, with the values a and b at its ends.
                    for (std::size_t j = 0; j + 1 < k; ++j) {
                        detail::BasisRow v{}, a{}, b{};
                        p.basis.in_cell(j, p.basis.knot(j), v, nullptr, &a);
                        p.basis.in_cell(j, p.basis.knot(j + 1), v, nullptr, &b);
                        const double w = roughness * (p.basis.knot(j + 1) - p.basis.knot(j)) / 6.0;
                        detail::BasisRow sum = a;
                        for (std::size_t m = 0; m < 4; ++m) {
                            sum.w[m] = a.w[m] + b.w[m];
                        }
                        // 2 a a^T + a b^T + b a^T + 2 b b^T = (a + b)(a + b)^T + a a^T + b b^T
                        p.factor.add_outer(sum, wd, w);
                        p.factor.add_outer(a, wd, w);
                        p.factor.add_outer(b, wd, w);
                    }
                }
                if (!p.factor.factor()) {
                    errors::throw_invalid(function, "the normal equations are not positive definite: too few distinct "
                                                    "abscissae for the knots, or a roughness so large that the "
                                                    "observations no longer count beside it");
                }
                p.c = solve(p.basis, p.factor, roughness, p.rows, y);
                p.coefficients = coefficients_of(axis, p.basis, p.c, tails);
                return p;
            }
        };

        LeastSquaresFit(Parts parts, A&& axis, std::span<const double> x, double roughness, Tails tails)
            : Base(Curve<A, 3>(std::move(axis), std::move(parts.coefficients)), tails), roughness_(roughness),
              x_(x.begin(), x.end()), basis_(std::move(parts.basis)), factor_(std::move(parts.factor)),
              rows_(std::move(parts.rows)), c_(std::move(parts.c)) {}

        double roughness_;
        std::vector<double> x_;
        detail::NaturalBSplines basis_;
        detail::Band4 factor_;               ///< the Cholesky factor of M^T M + roughness Omega
        std::vector<detail::BasisRow> rows_; ///< the row of M of each observation
        std::vector<double> c_;
    };

    /// The least-squares natural cubic spline on the knots of `axis` through the observations (x, y), with the
    /// roughness penalty `roughness * integral f''^2` (0 for none), as a cubic curve with the given tails (straight
    /// lines by default: the spline's own).
    template<Axis A>
    [[nodiscard]] LeastSquaresFit<A> fit_least_squares(A axis, std::span<const double> x, std::span<const double> y,
                                                       double roughness = 0.0,
                                                       Tails tails = {Extrap::linear, Extrap::linear}) {
        return LeastSquaresFit<A>(std::move(axis), x, y, roughness, tails);
    }

} // namespace math::interp
VX_TARGET_END
