#pragma once

/// Cubic curves from a slope rule (<vx/math/interp/slopes.hpp>): `fit_cubic(axis, y, rule, tails)`.
///
/// The fit computes the slopes with the rule's plain path (no Jacobian), then the cubic Hermite curve through
/// (x_i, y_i, d_i) exactly as `fit_hermite` does: the result is a plain `Curve<A, 3>`, so the evaluation, the span
/// kernels of <vx/array.hpp> and the bitwise lane contract are those of every degree-3 curve. The rule's state (its
/// factorization or its Jacobian rows) is built on the first call that needs it and kept, so that
///
///     fit.adjoint(acc, ybar)          // stage 2: Hermite's (ybar, dbar), then ybar += J_d^T dbar, once per sweep
///     fit.adjoint(acc, ybar, pbar)    // also the adjoints of the rule's own data (ClampedSpline's d0, dn)
///     fit.tangent(dy)                 // the curve of df for a data perturbation: J_d dy, then the Hermite curve
///     fit.tangent(dy, dp)             //   (and of the rule's data)
///
/// cost one back-substitution at most after the first call (which costs a fit with the Jacobian) and allocate only
/// their O(n) scratch, never per query. `adjoint` adds to `ybar` (and `pbar`); `<fbar, df> = <ybar, dy> + <pbar, dp>`
/// holds to a few ULP (tests/vx/test_interp_slopes.cpp). For the limited rules, J is the Jacobian of the branch the
/// fit took at y (see slopes.hpp): `tangent` is the derivative of the fit in the direction dy, not a refit. The state
/// has the slopes of the plain fit to the bit, so the curve and the maps agree whichever came first.
///
/// `adjoint`, `tangent` and `state` are const and may be called from several threads at once on one fit: the state is
/// built once (`std::call_once`). Copies of a fit share the state (and the data it is built from).
///
/// The rule sees the knots `axis.knot(i)`; the cells are scaled by `axis.width(k)` (the same differences on a sorted
/// axis; `dx` on a uniform axis, whose knots `x0 + i dx` are rounded).
///
/// Extended tails (`Extrap::extend`, the end cell's cubic continued) of the rules that commute with lines
/// (`NaturalSpline`, `ClampedSpline`, `NotAKnot`, `Bessel`, `SecantMean`: linear, and exact on a line) are fitted to
/// the data less the end cell's secant line, so that their c2 and c3, which t^2 and t^3 multiply far from the knot,
/// keep the digits of the deviations instead of the rounding of two nearly equal slopes (`detail::extended_tail`); far
/// tails are then within a few tens of ulp of the same fit in long double where the plain formula lost thousands. The
/// other rules (the periodic spline, the Akima rules, the monotone rules and the filters) keep the plain formula, and
/// nothing else changes: the interior cells and the flat and linear tails are the bits of the plain formula.
///
/// Errors: those of the rule, and `array.size_mismatch` when `y`, `ybar`, `dy`, `pbar` or `dp` has the wrong length
/// (`pbar` and `dp` have `Rule::parameters` elements, or none).

#include "vx/math/interp/axis.hpp"
#include "vx/math/interp/curve.hpp"
#include "vx/math/interp/fit.hpp"
#include "vx/math/interp/slopes.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math::interp {

    namespace detail {

        /// The knots of an axis as a span: the axis's own array where it holds one (a sorted axis), else computed.
        template<Axis A>
        class KnotsOf {
          public:
            explicit KnotsOf(const A& axis) {
                if constexpr (requires { axis.knots(); }) {
                    span_ = axis.knots();
                } else {
                    own_.resize(axis.size());
                    for (std::size_t i = 0; i < own_.size(); ++i) {
                        own_[i] = axis.knot(i);
                    }
                    span_ = own_;
                }
            }
            KnotsOf(const KnotsOf&) = delete;
            KnotsOf& operator=(const KnotsOf&) = delete;

            [[nodiscard]] std::span<const double> span() const noexcept { return span_; }

          private:
            std::vector<double> own_;
            std::span<const double> span_;
        };

        /// Rules whose slopes of `y + a + b x` are their slopes of y plus b, the slope of the line (linear, and exact
        /// on lines): the extended tails of their curves are fitted to the data less the end cell's secant line.
        template<class R>
        inline constexpr bool commutes_with_lines = false;
        template<>
        inline constexpr bool commutes_with_lines<NaturalSpline> = true;
        template<>
        inline constexpr bool commutes_with_lines<ClampedSpline> = true;
        template<>
        inline constexpr bool commutes_with_lines<NotAKnot> = true;
        template<>
        inline constexpr bool commutes_with_lines<Bessel> = true;
        template<>
        inline constexpr bool commutes_with_lines<SecantMean> = true;

        /// The rule for the data less a line of slope s: the same rule, its given end slopes less s.
        template<class R>
        [[nodiscard]] R less_line(const R& rule, double s) noexcept {
            if constexpr (std::is_same_v<R, ClampedSpline>) {
                return ClampedSpline(rule.d0 - s, rule.dn - s);
            } else {
                return rule;
            }
        }

        /// `a - b = d + e` exactly (Knuth's TwoSum on a and -b).
        [[nodiscard]] VX_INLINE double two_difference(double a, double b, double& e) noexcept {
            const double d = a - b;
            const double bb = d - a;
            e = (a - (d - bb)) - (b + bb);
            return d;
        }

        /// The end condition of a spline rule (both of its ends have the same).
        template<class R>
        inline constexpr SplineEnd k_spline_end = SplineEnd::natural;
        template<>
        inline constexpr SplineEnd k_spline_end<ClampedSpline> = SplineEnd::clamped;
        template<>
        inline constexpr SplineEnd k_spline_end<NotAKnot> = SplineEnd::not_a_knot;

        /// The knots a tail is refitted on: the end knot's side of at most this many. For a spline, a longer grid is
        /// cut there and the slope at the cut is the fit's own (already good to its last bits); its error reaches the
        /// end slopes divided by at least 2 per row (the rows are diagonally dominant by 2; by 3.7 on even knots). The
        /// two end slopes of a local rule read the three knots nearest the end, and 4 knots keep the second of them an
        /// interior one: the bits of any wider window.
        template<class R>
        inline constexpr std::size_t k_tail_window = std::is_base_of_v<LocalRule<R>, R> ? 4 : 6;

        /// Rewrites the extended tail on one side (`left`: cell 0, else cell n) of the coefficients `coef` (4 blocks of
        /// n + 1) of the curve through `y` with the slopes `slopes` of `rule`, for a rule that commutes with lines and
        /// n >= 2.
        ///
        /// The extended tail is the end cell's cubic continued: `c2 = 3 delta - 2 m0 - m1` and `c3 = m0 + m1 - 2 delta`
        /// are differences of nearly equal terms (the slopes h d are close to the secant h s), so their rounding is
        /// that of the slopes, and t^2 and t^3 multiply it far from the knot. Here the rule fits the deviations `r_i =
        /// (y_i - y_e) - s (x_i - x_e)` from the end cell's secant line (s rounded, r compensated: the errors of the
        /// two differences and of the product are added back), whose slopes `d'` are the small differences themselves;
        /// then `c1 = h s + h d'_e` and c2, c3 are the usual formulas on r and d'. The line has no c2 or c3, so the
        /// curve is the same in exact arithmetic, and its tail keeps the digits of the deviations.
        template<Axis A, class R>
        void extended_tail(const A& axis, std::span<const double> y, std::span<const double> slopes, const R& rule,
                           bool left, std::span<double> coef) {
            const std::size_t n = axis.size();
            constexpr std::size_t k_window = k_tail_window<R>;
            const std::size_t w = std::min(n, k_window);
            const std::size_t b = left ? 0 : n - w; // the window is knots b .. b + w - 1
            const std::size_t e = left ? 0 : n - 1; // its end knot
            const std::size_t f = left ? 1 : n - 2; // and the knot next to it
            double xs[k_window]{}; // (GCC warns of an uninitialized read otherwise: it does not see n >= 2)
            double r[k_window], d[k_window], work[2 * k_window];
            // The knots the rule sees: a sorted axis's own; on a uniform axis the grid relative to the end knot, (i -
            // e) dx (the rules see x through its differences only), whose rounding near the end knot is far below that
            // of the knots x0 + i dx themselves.
            for (std::size_t i = 0; i < w; ++i) {
                if constexpr (A::kind == interpolation::AxisKind::uniform) {
                    xs[i] = static_cast<double>(static_cast<std::ptrdiff_t>(b + i) - static_cast<std::ptrdiff_t>(e)) *
                            axis.width(0);
                } else {
                    xs[i] = axis.knot(b + i);
                }
            }
            // The distance of knot i from the end knot, as hi + lo exactly: the difference of the knots on a sorted
            // axis; on a uniform axis (i - e) dx, from the grid itself (the curve's nodes are x0 + i dx: its knots are
            // their roundings, which would put s times their rounding into r).
            const auto distance = [&](std::size_t i, double& lo) {
                if constexpr (A::kind == interpolation::AxisKind::uniform) {
                    const double steps =
                        static_cast<double>(static_cast<std::ptrdiff_t>(b + i) - static_cast<std::ptrdiff_t>(e));
                    const double width = axis.width(0);
                    const double hi = steps * width;
                    lo = fma(steps, width, -hi);
                    return hi;
                } else {
                    return two_difference(xs[i], xs[e - b], lo);
                }
            };
            double lo_f = 0.0;
            const double s = (y[f] - y[e]) / distance(f - b, lo_f);
            for (std::size_t i = 0; i < w; ++i) {
                double ey = 0.0, ex = 0.0, ue = 0.0;
                const double dy = two_difference(y[b + i], y[e], ey);
                const double dx = distance(i, ex);
                const double p = s * dx;
                const double pe = fma(s, dx, -p);
                const double u = two_difference(dy, p, ue);
                r[i] = u + ((ue - pe) + fma(-s, ex, ey));
            }
            r[e - b] = 0.0;
            const std::span<const double> xw(xs, w), rw(r, w);
            const std::span<double> dw(d, w), workw(work, 2 * w);
            const R shifted = less_line(rule, s);
            if constexpr (std::is_base_of_v<LocalRule<R>, R>) {
                double secants[k_window];
                fill_secants(xs, r, secants, w);
                RuleAccess::slopes_from_secants(shifted, xw, rw, std::span<const double>(secants, w - 1), workw, dw);
            } else if (w == n) {
                RuleAccess::slopes_from_secants(shifted, xw, rw, {}, workw, dw);
            } else { // the rule's end condition at the end knot, the fit's slope (less the line's) at the cut
                double d0 = 0.0, dn = 0.0;
                if constexpr (std::is_same_v<R, ClampedSpline>) {
                    d0 = shifted.d0;
                    dn = shifted.dn;
                }
                if (left) {
                    spline_plain(xw, rw, workw, dw, k_spline_end<R>, SplineEnd::clamped, d0, slopes[w - 1] - s);
                } else {
                    spline_plain(xw, rw, workw, dw, SplineEnd::clamped, k_spline_end<R>, slopes[b] - s, dn);
                }
            }
            const std::size_t m = n + 1;
            double* c1 = coef.data() + m;
            double* c2 = c1 + m;
            double* c3 = c2 + m;
            if (left) {
                const double h = axis.width(0);
                const double a0 = h * d[0], a1 = h * d[1], r1 = r[1];
                c1[0] = fma(h, s, a0);
                c2[0] = fma(3.0, r1, -fma(2.0, a0, a1));
                c3[0] = fma(-2.0, r1, a0 + a1);
            } else { // re-expanded at the last knot: p(1 + t) = y1 + m1 t + (m0 + 2 m1 - 3 delta) t^2 + c3 t^3
                const double h = axis.width(n);
                const double a0 = h * d[w - 2], a1 = h * d[w - 1], rp = r[w - 2]; // delta = r_{n-1} - r_{n-2} = -rp
                c1[n] = fma(h, s, a1);
                c2[n] = fma(3.0, rp, fma(2.0, a1, a0));
                c3[n] = fma(2.0, rp, a0 + a1);
            }
        }

        /// The extended tails of a curve fitted by a rule that commutes with lines, refitted on the deviations.
        template<Axis A, class R>
        void extended_tails(const A& axis, std::span<const double> y, std::span<const double> slopes, const R& rule,
                            const Tails& tails, std::span<double> coef) {
            if constexpr (commutes_with_lines<R>) {
                if (axis.size() >= 2) {
                    if (tails.left == Extrap::extend) {
                        extended_tail(axis, y, slopes, rule, true, coef);
                    }
                    if (tails.right == Extrap::extend) {
                        extended_tail(axis, y, slopes, rule, false, coef);
                    }
                }
            }
        }

    } // namespace detail

    /// A cubic Hermite curve whose slopes come from a rule, and its maps.
    template<Axis A, SlopeRule R>
    class CubicFit : public FitBase<A, 3> {
        using Base = FitBase<A, 3>;

      public:
        using Base::curve;
        using Base::tails;

        CubicFit(A axis, std::span<const double> y, R rule = R{}, Tails tails = {})
            : CubicFit(std::move(axis), Parts::make(axis, y, rule, tails), std::move(rule), tails) {}

        [[nodiscard]] const R& rule() const noexcept { return rule_; }
        /// The slopes d_i at the knots, per unit of x.
        [[nodiscard]] std::span<const double> slopes() const noexcept { return d_; }
        /// The rule's state: its factorization or Jacobian rows (`state().adjoint(dbar, ybar, pbar)` maps slope
        /// adjoints to the data's). Built on the first call (from the fit's own copy of y), then kept.
        [[nodiscard]] const typename R::State& state() const {
            Lazy& lazy = *lazy_;
            std::call_once(lazy.once, [&] {
                const std::size_t n = curve().size();
                // Block c0 of the coefficients is y_0 .. y_{n-1} in cells 1 .. n (fit.hpp): the fit's copy of y.
                const std::span<const double> y = curve().coefficients().subspan(1, n);
                const detail::KnotsOf<A> knots(curve().axis());
                std::vector<double> d(n);
                lazy.state.emplace(rule_.fit_slopes(knots.span(), y, d));
            });
            return *lazy.state;
        }

        /// Stage 2: `ybar += J^T cbar` with `cbar` the buffer of stage 1, through the slopes.
        void adjoint(const NodeAdjoint& acc, std::span<double> ybar) const { adjoint(acc, ybar, {}); }

        /// Stage 2, with the adjoints of the rule's own data added to `pbar` (`R::parameters` elements, or none).
        void adjoint(const NodeAdjoint& acc, std::span<double> ybar, std::span<double> pbar) const {
            const std::size_t n = curve().size();
            detail::check_adjoint("vx::math::interp::CubicFit::adjoint", acc, n + 1, 3);
            detail::check_data("vx::math::interp::CubicFit::adjoint", n, ybar.size());
            detail::check_parameters("vx::math::interp::CubicFit::adjoint", R::parameters, pbar.size());
            std::vector<double> dbar(n, 0.0);
            detail::hermite_pullback(curve().axis(), tails(), acc.data(), ybar.data(), dbar.data());
            state().adjoint(dbar, ybar, pbar);
        }

        /// The curve of the perturbation `dy` of the data (and `dp` of the rule's own data).
        [[nodiscard]] Curve<A, 3> tangent(std::span<const double> dy, std::span<const double> dp = {}) const {
            const std::size_t n = curve().size();
            detail::check_data("vx::math::interp::CubicFit::tangent", n, dy.size());
            detail::check_parameters("vx::math::interp::CubicFit::tangent", R::parameters, dp.size());
            std::vector<double> dd(n, 0.0);
            state().tangent(dy, dp, dd);
            std::vector<double> c = detail::hermite_coefficients(curve().axis(), dy, dd, tails());
            if constexpr (detail::commutes_with_lines<R>) { // the extended tails as the fit makes them, on (dy, dp)
                if constexpr (std::is_same_v<R, ClampedSpline>) {
                    const ClampedSpline at_dp = dp.empty() ? ClampedSpline() : ClampedSpline(dp[0], dp[1]);
                    detail::extended_tails(curve().axis(), dy, dd, at_dp, tails(), c);
                } else {
                    detail::extended_tails(curve().axis(), dy, dd, rule_, tails(), c);
                }
            }
            return this->template on_axis<3>(std::move(c));
        }

      private:
        /// The state, built at most once and shared by the copies of the fit.
        struct Lazy {
            std::once_flag once;
            std::optional<typename R::State> state;
        };

        struct Parts {
            std::vector<double> d;
            std::vector<double> coefficients;

            /// The plain fit. The coefficient array is the scratch of the slopes until the coefficients are written:
            /// block c0 holds the knots of a uniform axis, c1 the secants, c2 and c3 the rule's work (2 n doubles).
            static Parts make(const A& axis, std::span<const double> y, const R& rule, const Tails& tails) {
                const std::size_t n = axis.size();
                detail::check_data("vx::math::interp::fit_cubic", n, y.size());
                const std::size_t m = n + 1;
                Parts p{std::vector<double>(n), std::vector<double>(4 * m)};
                double* scratch = p.coefficients.data();
                std::span<const double> x;
                if constexpr (requires { axis.knots(); }) {
                    x = axis.knots();
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        scratch[i] = axis.knot(i);
                    }
                    x = std::span<const double>(scratch, n);
                }
                detail::check_slope_input("vx::math::interp::fit_cubic", x, n, n);
                double* secants = scratch + m;
                if constexpr (detail::reads_secants<R>) {
                    detail::fill_secants(x.data(), y.data(), secants, n);
                }
                detail::RuleAccess::slopes_from_secants(rule, x, y, std::span<const double>(secants, n - 1),
                                                        std::span<double>(scratch + 2 * m, 2 * m), p.d);
                detail::hermite_coefficients_into(axis, y, p.d, tails, p.coefficients);
                if constexpr (detail::commutes_with_lines<R>) {
                    if (tails.left == Extrap::extend || tails.right == Extrap::extend) {
                        detail::extended_tails(axis, y, p.d, rule, tails, p.coefficients);
                    }
                }
                return p;
            }
        };

        // The axis and the rule arrive as references: nothing is moved before `Parts::make` has read them (the order in
        // which the arguments of the delegating call are evaluated is unspecified).
        CubicFit(A&& axis, Parts parts, R&& rule, Tails tails)
            : Base(Curve<A, 3>(std::move(axis), std::move(parts.coefficients)), tails), rule_(std::move(rule)),
              d_(std::move(parts.d)), lazy_(std::make_shared<Lazy>()) {}

        R rule_;
        std::vector<double> d_;
        std::shared_ptr<Lazy> lazy_;
    };

    /// The cubic Hermite curve through `y` on `axis` with the slopes of `rule`, and its maps.
    template<Axis A, SlopeRule R>
    [[nodiscard]] CubicFit<A, R> fit_cubic(A axis, std::span<const double> y, R rule, Tails tails = {}) {
        return CubicFit<A, R>(std::move(axis), y, std::move(rule), tails);
    }

} // namespace math::interp
VX_TARGET_END
