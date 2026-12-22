#pragma once

/// Fits: from data to a curve (<vx/math/interp/curve.hpp>), and the maps that go with them.
///
/// - `fit_linear(axis, y, tails)`: the polynomial of cell k is `y_{k-1} + t (y_k - y_{k-1})`.
/// - `fit_step(axis, y, side)`: `StepSide::flat_left` is Vector's `FlatLeft` (`f = y_i` on `[x_i, x_{i+1})`),
/// `flat_right`
///   its `FlatRight` (`f = y_i` on `(x_{i-1}, x_i]`); the fit sets the tie rule of the axis that the side needs. Both
///   are flat beyond the end knots.
/// - `fit_hermite(axis, y, d, tails)`: the cubic through the values `y_i` with the slopes `d_i` (per unit of x) at the
///   knots, C1. The rules that make the slopes (natural spline, PCHIP, Akima, ...) are brick 3.4b; they all end here.
///
/// Every fit here is linear in its data with knots and tails fixed, so a fit object gives, besides the curve:
///
///     fit.adjoint(acc, ybar)       // stage 2: the coefficient adjoints of stage 1 to the data's, O(n), once per sweep
///     fit.tangent(dy)              // the curve of the data perturbation: df = sum_k w_k(x) (J dy)_k, forward mode
///
/// (`HermiteFit` has `ybar` and `dbar`, and `tangent(dy, dd)`.) `adjoint` adds to `ybar` (it does not clear it), and
/// reads the buffer of `Curve::adjoint` / `CurveView::adjoint` after the sweep; `<fbar, df> = <ybar, dy>` holds for any
/// `fbar` and `dy` to a few ULP (tests/vx/test_interp.cpp). The coefficients are written as the derivation says, in
/// plain loops over doubles: this code is compiled per target like the rest, and every operation is exact.
///
/// The tails: with n = 1 knot there is no cell to continue, so `linear` and `extend` give the line through the knot
/// with the knot's slope (0 for a linear fit, `d_0` for Hermite); `flat` gives the constant. `extend` of a linear fit
/// is `linear` (the end cell is a line).
///
/// Errors: `array.size_mismatch` when a data span does not have n elements, and the errors of the axis constructors.

#include "vx/base/error.hpp"
#include "vx/math/interp/axis.hpp"
#include "vx/math/interp/curve.hpp"
#include "vx/simd/real.hpp"

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math::interp {

    /// Which side of a knot a step function takes its value from: Vector's `FlatLeft` and `FlatRight`.
    enum class StepSide { flat_left, flat_right };

    namespace detail {

        inline void check_data(const char* function, std::size_t n, std::size_t got) {
            if (got != n) {
                errors::throw_size_mismatch(function, n, got);
            }
        }

        // ---- degree 0 ------------------------------------------------------------------------------------------

        template<Axis A>
        [[nodiscard]] std::vector<double> step_coefficients(const A& axis, std::span<const double> y, StepSide side) {
            const std::size_t n = axis.size();
            check_data("vx::math::interp::fit_step", n, y.size());
            std::vector<double> c(n + 1);
            c[0] = y[0];
            c[n] = y[n - 1];
            for (std::size_t k = 1; k < n; ++k) {
                c[k] = side == StepSide::flat_left ? y[k - 1] : y[k];
            }
            return c;
        }

        template<Axis A>
        void step_pullback(const A& axis, StepSide side, const double* cbar, double* ybar) noexcept {
            const std::size_t n = axis.size();
            ybar[0] += cbar[0];
            ybar[n - 1] += cbar[n];
            for (std::size_t k = 1; k < n; ++k) {
                ybar[side == StepSide::flat_left ? k - 1 : k] += cbar[k];
            }
        }

        // ---- degree 1 ------------------------------------------------------------------------------------------

        template<Axis A>
        [[nodiscard]] std::vector<double> linear_coefficients(const A& axis, std::span<const double> y,
                                                              const Tails& tails) {
            const std::size_t n = axis.size();
            check_data("vx::math::interp::fit_linear", n, y.size());
            const std::size_t m = n + 1;
            std::vector<double> store(2 * m, 0.0);
            double* c0 = store.data();
            double* c1 = c0 + m;
            for (std::size_t k = 1; k < n; ++k) {
                c0[k] = y[k - 1];
                c1[k] = y[k] - y[k - 1];
            }
            c0[0] = y[0];
            c0[n] = y[n - 1];
            // A tail that is not flat continues the end cell: its slope is the end cell's (none with one knot).
            if (n >= 2 && tails.left != Extrap::flat) {
                c1[0] = c1[1];
            }
            if (n >= 2 && tails.right != Extrap::flat) {
                c1[n] = c1[n - 1];
            }
            return store;
        }

        template<Axis A>
        void linear_pullback(const A& axis, const Tails& tails, const double* cbar, double* ybar) noexcept {
            const std::size_t n = axis.size();
            for (std::size_t k = 1; k < n; ++k) {
                const double a0 = cbar[2 * k], a1 = cbar[2 * k + 1];
                ybar[k - 1] += a0 - a1;
                ybar[k] += a1;
            }
            ybar[0] += cbar[0];
            if (n >= 2 && tails.left != Extrap::flat) {
                ybar[0] -= cbar[1];
                ybar[1] += cbar[1];
            }
            const double r0 = cbar[2 * n], r1 = cbar[2 * n + 1];
            ybar[n - 1] += r0;
            if (n >= 2 && tails.right != Extrap::flat) {
                ybar[n - 1] += r1;
                ybar[n - 2] -= r1;
            }
        }

        // ---- degree 3 (cubic Hermite) --------------------------------------------------------------------------

        /// The cells between the knots (1 .. n - 1) of `hermite_coefficients`. The outputs are declared not to alias
        /// the inputs or each other (`__restrict`, GCC's), so that the loop vectorizes.
        template<Axis A>
        void hermite_cells(const A& axis, const double* __restrict y, const double* __restrict d, double* __restrict c0,
                           double* __restrict c1, double* __restrict c2, double* __restrict c3,
                           std::size_t n) noexcept {
            for (std::size_t k = 1; k < n; ++k) {
                const double h = axis.width(k);
                const double delta = y[k] - y[k - 1];
                const double m0 = h * d[k - 1], m1 = h * d[k];
                c0[k] = y[k - 1];
                c1[k] = m0;
                c2[k] = fma(3.0, delta, -fma(2.0, m0, m1));
                c3[k] = fma(-2.0, delta, m0 + m1);
            }
        }

        /// The cubic of a cell of width h through (y0, d0) and (y1, d1) in its local coordinate t: with the slopes
        /// m0 = h d0, m1 = h d1 and delta = y1 - y0, `c0 = y0, c1 = m0, c2 = 3 delta - 2 m0 - m1, c3 = -2 delta + m0 +
        /// m1`. Writes every one of the `4 (n + 1)` coefficients into `store` (which must not overlap `y` or `d`).
        template<Axis A>
        void hermite_coefficients_into(const A& axis, std::span<const double> y, std::span<const double> d,
                                       const Tails& tails, std::span<double> store) {
            const std::size_t n = axis.size();
            check_data("vx::math::interp::fit_hermite", n, y.size());
            check_data("vx::math::interp::fit_hermite", n, d.size());
            const std::size_t m = n + 1;
            check_data("vx::math::interp::fit_hermite", 4 * m, store.size());
            double* c0 = store.data();
            double* c1 = c0 + m;
            double* c2 = c1 + m;
            double* c3 = c2 + m;
            hermite_cells(axis, y.data(), d.data(), c0, c1, c2, c3, n);
            c0[0] = y[0];
            c0[n] = y[n - 1];
            c1[0] = c2[0] = c3[0] = 0.0;
            c1[n] = c2[n] = c3[n] = 0.0;
            // Left tail: the line through the first knot with its slope, or the first cell continued to the left (its
            // own frame: origin x_0, t < 0).
            if (tails.left == Extrap::extend && n >= 2) {
                c1[0] = c1[1];
                c2[0] = c2[1];
                c3[0] = c3[1];
            } else if (tails.left != Extrap::flat) {
                c1[0] = axis.width(0) * d[0];
            }
            // Right tail: the line through the last knot with its slope, or the last cell continued to the right,
            // re-expanded at the last knot (origin x_{n-1}): p(1 + s) = y1 + m1 s + (m0 + 2 m1 - 3 delta) s^2 + c3 s^3.
            if (tails.right == Extrap::extend && n >= 2) {
                const double h = axis.width(n);
                const double delta = y[n - 1] - y[n - 2];
                const double m0 = h * d[n - 2], m1 = h * d[n - 1];
                c1[n] = m1;
                c2[n] = fma(-3.0, delta, fma(2.0, m1, m0));
                c3[n] = c3[n - 1];
            } else if (tails.right != Extrap::flat) {
                c1[n] = axis.width(n) * d[n - 1];
            }
        }

        template<Axis A>
        [[nodiscard]] std::vector<double> hermite_coefficients(const A& axis, std::span<const double> y,
                                                               std::span<const double> d, const Tails& tails) {
            const std::size_t n = axis.size();
            check_data("vx::math::interp::fit_hermite", n, y.size());
            check_data("vx::math::interp::fit_hermite", n, d.size());
            std::vector<double> store(4 * (n + 1));
            hermite_coefficients_into(axis, y, d, tails, store);
            return store;
        }

        /// `J^T` of `hermite_coefficients`: the coefficient adjoints `cbar` (cell by cell, 4 per cell) to the adjoints
        /// of the values and the slopes, added to `ybar` and `dbar`.
        template<Axis A>
        void hermite_pullback(const A& axis, const Tails& tails, const double* cbar, double* ybar,
                              double* dbar) noexcept {
            const std::size_t n = axis.size();
            // One interior cell k (or the first cell continued, with the adjoints of the left tail).
            const auto cell = [&](std::size_t k, double h, const double* a) {
                ybar[k - 1] += fma(2.0, a[3], fma(-3.0, a[2], a[0]));
                ybar[k] += fma(-2.0, a[3], 3.0 * a[2]);
                dbar[k - 1] += h * (a[1] - fma(2.0, a[2], -a[3]));
                dbar[k] += h * (a[3] - a[2]);
            };
            for (std::size_t k = 1; k < n; ++k) {
                cell(k, axis.width(k), cbar + 4 * k);
            }

            const double* l = cbar;
            if (tails.left == Extrap::extend && n >= 2) {
                cell(1, axis.width(0), l);
            } else {
                ybar[0] += l[0];
                if (tails.left != Extrap::flat) {
                    dbar[0] += axis.width(0) * l[1];
                }
            }
            const double* r = cbar + 4 * n;
            if (tails.right == Extrap::extend && n >= 2) {
                const double h = axis.width(n);
                ybar[n - 1] += fma(-2.0, r[3], fma(-3.0, r[2], r[0]));
                ybar[n - 2] += fma(2.0, r[3], 3.0 * r[2]);
                dbar[n - 2] += h * (r[2] + r[3]);
                dbar[n - 1] += h * (r[1] + fma(2.0, r[2], r[3]));
            } else {
                ybar[n - 1] += r[0];
                if (tails.right != Extrap::flat) {
                    dbar[n - 1] += axis.width(n) * r[1];
                }
            }
        }

        inline void check_adjoint(const char* function, const NodeAdjoint& acc, std::size_t cells, int degree) {
            if (acc.cells() != cells || acc.stride() != static_cast<std::size_t>(degree) + 1) {
                errors::throw_size_mismatch(function, cells * (static_cast<std::size_t>(degree) + 1),
                                            acc.values().size());
            }
        }

    } // namespace detail

    /// What every fit shares: its curve, the tails it was fitted with, and the curve's evaluation, forwarded. A fit
    /// `f` evaluates as its curve does: `f(x)`, `f.value_and_slope(x)`, `f.second_derivative(x)` on a double or a
    /// batch; `f.curve()` is the plain `Curve<A, Degree>` (for the span kernels and `view()`); `f.make_adjoint()` the
    /// stage-1 buffer of its adjoint (`f.curve().adjoint(x, fbar, acc)` adds a query to it, `f.adjoint(acc, ...)` maps
    /// it to the data).
    template<Axis A, int Degree>
    class FitBase {
      public:
        [[nodiscard]] const Curve<A, Degree>& curve() const noexcept { return curve_; }
        [[nodiscard]] const Tails& tails() const noexcept { return tails_; }
        /// The number of knots.
        [[nodiscard]] std::size_t size() const noexcept { return curve_.size(); }
        [[nodiscard]] NodeAdjoint make_adjoint() const { return curve_.make_adjoint(); }

        template<Real R>
        [[nodiscard]] R operator()(R x) const noexcept {
            return curve_(x);
        }
        template<Real R>
        [[nodiscard]] Jet<R> value_and_slope(R x) const noexcept {
            return curve_.value_and_slope(x);
        }
        template<Real R>
        [[nodiscard]] R second_derivative(R x) const noexcept {
            return curve_.second_derivative(x);
        }

      protected:
        FitBase(Curve<A, Degree> curve, Tails tails) : tails_(tails), curve_(std::move(curve)) {}

        /// A curve on this fit's axis.
        template<int D>
        [[nodiscard]] Curve<A, D> on_axis(std::vector<double> coefficients) const {
            return Curve<A, D>(curve_.axis(), std::move(coefficients));
        }

      private:
        Tails tails_;
        Curve<A, Degree> curve_;
    };

    /// A piecewise linear curve and its maps.
    template<Axis A>
    class LinearFit : public FitBase<A, 1> {
        using Base = FitBase<A, 1>;

      public:
        using Base::curve;
        using Base::tails;

        LinearFit(A axis, std::span<const double> y, Tails tails = {}) : Base(make(std::move(axis), y, tails), tails) {}

        /// Stage 2: `ybar += J^T cbar`, with `cbar` the buffer of stage 1. `ybar` has n elements.
        void adjoint(const NodeAdjoint& acc, std::span<double> ybar) const {
            const std::size_t n = curve().size();
            detail::check_adjoint("vx::math::interp::LinearFit::adjoint", acc, n + 1, 1);
            detail::check_data("vx::math::interp::LinearFit::adjoint", n, ybar.size());
            detail::linear_pullback(curve().axis(), tails(), acc.data(), ybar.data());
        }

        /// The curve of the perturbation `dy` of the data: the same fit applied to `dy`.
        [[nodiscard]] Curve<A, 1> tangent(std::span<const double> dy) const {
            return this->template on_axis<1>(detail::linear_coefficients(curve().axis(), dy, tails()));
        }

      private:
        static Curve<A, 1> make(A axis, std::span<const double> y, const Tails& tails) {
            std::vector<double> c = detail::linear_coefficients(axis, y, tails);
            return Curve<A, 1>(std::move(axis), std::move(c));
        }
    };

    /// A step function and its maps. The tie rule of the axis is set to what the side needs.
    template<Axis A>
    class StepFit : public FitBase<A, 0> {
        using Base = FitBase<A, 0>;

      public:
        using Base::curve;

        StepFit(A axis, std::span<const double> y, StepSide side)
            : Base(make(std::move(axis), y, side), Tails{}), side_(side) {}

        [[nodiscard]] StepSide side() const noexcept { return side_; }

        void adjoint(const NodeAdjoint& acc, std::span<double> ybar) const {
            const std::size_t n = curve().size();
            detail::check_adjoint("vx::math::interp::StepFit::adjoint", acc, n + 1, 0);
            detail::check_data("vx::math::interp::StepFit::adjoint", n, ybar.size());
            detail::step_pullback(curve().axis(), side_, acc.data(), ybar.data());
        }

        [[nodiscard]] Curve<A, 0> tangent(std::span<const double> dy) const {
            return this->template on_axis<0>(detail::step_coefficients(curve().axis(), dy, side_));
        }

      private:
        static Curve<A, 0> make(A axis, std::span<const double> y, StepSide side) {
            std::vector<double> c = detail::step_coefficients(axis, y, side);
            return Curve<A, 0>(axis.with_tie(side == StepSide::flat_left ? Tie::right : Tie::left), std::move(c));
        }

        StepSide side_;
    };

    /// A cubic Hermite curve and its maps.
    template<Axis A>
    class HermiteFit : public FitBase<A, 3> {
        using Base = FitBase<A, 3>;

      public:
        using Base::curve;
        using Base::tails;

        HermiteFit(A axis, std::span<const double> y, std::span<const double> d, Tails tails = {})
            : Base(make(std::move(axis), y, d, tails), tails) {}

        /// Stage 2: `ybar += J_y^T cbar`, `dbar += J_d^T cbar`. Both have n elements.
        void adjoint(const NodeAdjoint& acc, std::span<double> ybar, std::span<double> dbar) const {
            const std::size_t n = curve().size();
            detail::check_adjoint("vx::math::interp::HermiteFit::adjoint", acc, n + 1, 3);
            detail::check_data("vx::math::interp::HermiteFit::adjoint", n, ybar.size());
            detail::check_data("vx::math::interp::HermiteFit::adjoint", n, dbar.size());
            detail::hermite_pullback(curve().axis(), tails(), acc.data(), ybar.data(), dbar.data());
        }

        /// The curve of the perturbation of the values `dy` and of the slopes `dd`.
        [[nodiscard]] Curve<A, 3> tangent(std::span<const double> dy, std::span<const double> dd) const {
            return this->template on_axis<3>(detail::hermite_coefficients(curve().axis(), dy, dd, tails()));
        }

      private:
        static Curve<A, 3> make(A axis, std::span<const double> y, std::span<const double> d, const Tails& tails) {
            std::vector<double> c = detail::hermite_coefficients(axis, y, d, tails);
            return Curve<A, 3>(std::move(axis), std::move(c));
        }
    };

    template<Axis A>
    [[nodiscard]] LinearFit<A> fit_linear(A axis, std::span<const double> y, Tails tails = {}) {
        return LinearFit<A>(std::move(axis), y, tails);
    }

    template<Axis A>
    [[nodiscard]] StepFit<A> fit_step(A axis, std::span<const double> y, StepSide side) {
        return StepFit<A>(std::move(axis), y, side);
    }

    template<Axis A>
    [[nodiscard]] HermiteFit<A> fit_hermite(A axis, std::span<const double> y, std::span<const double> d,
                                            Tails tails = {}) {
        return HermiteFit<A>(std::move(axis), y, d, tails);
    }

} // namespace math::interp
VX_TARGET_END
