#pragma once

/// One-dimensional root finding on a bracket, for a `double` or a batch of independent problems (one per lane).
///
/// - `bracket_bisect`: Vector's bisection on a monotone predicate, unchanged (the form its callers use).
/// - `bisect`, `brent`, `chandrupatla`, `itp`: derivative-free solvers on a sign change, and `newton_bracketed` for a
///   function that also returns its slope (a `Jet`).
///
/// Which one: `brent` or `chandrupatla` for a smooth function (10 to 18 evaluations to the last bits on the battery of
/// tests/vx/test_root.cpp, where bisection takes about 50); `itp` when a worst case matters (never more than one
/// evaluation beyond bisection, but close to bisection's count on a wide bracket where regula falsi stays on one side);
/// `newton_bracketed` when the slope is cheap; `bisect` for a fixed, predictable count.
///
/// On a batch, every lane runs the steps its own `double` call would run and stops changing once it has settled; the
/// loop ends when every lane has settled or at the iteration cap. So when `f` computes each lane from that lane alone
/// with exact operations, every lane gives the bits of the `double` call, whatever its neighbours do. There is no
/// branch on a value: each step computes every candidate and selects per lane.
///
/// The solvers are never differentiated through their iterations. The derivative of a root `x*(theta)` of
/// `g(x, theta) = 0` comes from the implicit-function theorem: `root_tangent` and `root_adjoint` below, which need only
/// `dg/dx` at the root (`newton_bracketed` returns it; for the others, evaluate it once at the result).

#include "vx/simd/real.hpp"

#include <concepts>
#include <limits>
#include <utility>

VX_TARGET_BEGIN
namespace math {

    // ---- Vector's predicate bisection ------------------------------------------------------------------------------

    /// Bisects the bracket `[a, b]` on a monotone predicate: `above(mid)` true moves `b` to `mid`, false moves `a`.
    /// Runs at most `max_iter` midpoints and stops before a midpoint once `settled(a, b)` holds; `a` may exceed `b`
    /// (a bracket that runs against the axis). Returns the midpoint of the final bracket.
    template<class Above, class Settled>
    [[nodiscard]] double bracket_bisect(Above&& above, double a, double b, const int max_iter, Settled&& settled) {
        for (int it = 0; it < max_iter && !settled(a, b); ++it) {
            const double mid = 0.5 * (a + b);
            (above(mid) ? b : a) = mid;
        }
        return 0.5 * (a + b);
    }

    /// `bracket_bisect` with exactly `iterations` midpoints and no early stop.
    template<class Above>
    [[nodiscard]] double bracket_bisect(Above&& above, double a, double b, const int iterations) {
        return bracket_bisect(std::forward<Above>(above), a, b, iterations, [](double, double) { return false; });
    }

    // ---- Common vocabulary -----------------------------------------------------------------------------------------

    /// A value and its derivative: what `newton_bracketed` asks `f` for.
    template<Real R>
    struct Jet {
        R value;
        R slope;
    };

    /// When a solver stops. A lane has settled when its bracket is no wider than
    /// `abs_tolerance + 2 * rel_tolerance * |x|` (Brent's test, `x` the best point so far), when `f(x) == 0` exactly,
    /// or when no double lies strictly between the two ends. The default relative tolerance is Brent's `2 eps`
    /// (`eps = 2^-52`); a root at zero needs a positive `abs_tolerance` unless `f` hits zero exactly.
    struct RootOptions {
        double abs_tolerance{0.0};
        double rel_tolerance{0x1p-51};
        int max_iterations{100}; ///< evaluations of `f` after the ones at the ends of the bracket
    };

    /// The result of a solve. `x` is the evaluated point with the smallest `|f|` that the solver kept (an end of the
    /// final bracket), and `fx = f(x)`. A lane whose ends do not bracket a sign change (or hold a NaN) gives NaN for
    /// both and `converged` false.
    template<Real R>
    struct RootResult {
        R x;
        R fx;
        MaskOf<R> converged;
        int iterations; ///< the evaluations of `f` after the first two (the largest over the lanes)
    };

    /// `newton_bracketed`'s result: also `f'(x)`, which is what the implicit derivative of the root needs.
    template<Real R>
    struct NewtonResult {
        R x;
        R fx;
        R slope;
        MaskOf<R> converged;
        int iterations;
    };

    /// The tangent of a root: for `x*(theta)` with `g(x*, theta) = 0`, `dx* = -(dg/dtheta . dtheta) / (dg/dx)`.
    /// `g_theta_dot` is `dg/dtheta . dtheta` at the root.
    template<Real R>
    [[nodiscard]] VX_INLINE R root_tangent(R g_theta_dot, R g_x) noexcept {
        return -g_theta_dot / g_x;
    }

    /// The adjoint of a root: returns `lambda = -xbar / (dg/dx)`; the caller then adds `lambda * dg/dtheta` to the
    /// adjoint of each parameter theta (one vector-Jacobian product of `g`, at the root, in theta only).
    template<Real R>
    [[nodiscard]] VX_INLINE R root_adjoint(R xbar, R g_x) noexcept {
        return -xbar / g_x;
    }

    namespace detail {

        template<class F, class R>
        concept RootFunction = Real<R> && std::invocable<F&, R> && std::convertible_to<std::invoke_result_t<F&, R>, R>;

        template<class F, class R>
        concept JetFunction =
            Real<R> && std::invocable<F&, R> && std::convertible_to<std::invoke_result_t<F&, R>, Jet<R>>;

        /// True where `[a, b]` (either order) is no wider than the tolerance around `x`, or holds no double strictly
        /// inside. A NaN end counts as settled, so a lane that went wrong stops.
        template<Real R>
        [[nodiscard]] VX_INLINE MaskOf<R> bracket_settled(R a, R b, R x, const RootOptions& o) noexcept {
            const R width = abs(b - a);
            const R tol = fma(R(2.0 * o.rel_tolerance), abs(x), R(o.abs_tolerance));
            const R mid = R(0.5) * a + R(0.5) * b;
            const MaskOf<R> inside = (mid != a) && (mid != b);
            return !(width > tol) || !inside;
        }

        /// The sign test of the two ends: true where `fa` and `fb` are both non-zero and have the same sign, or where
        /// either is NaN (no bracket).
        template<Real R>
        [[nodiscard]] VX_INLINE MaskOf<R> no_sign_change(R fa, R fb) noexcept {
            const MaskOf<R> nan = (fa != fa) || (fb != fb);
            const MaskOf<R> same = ((fa > R(0.0)) && (fb > R(0.0))) || ((fa < R(0.0)) && (fb < R(0.0)));
            return nan || same;
        }

        /// The end with the smaller |f|, ties to `a`.
        template<Real R>
        [[nodiscard]] VX_INLINE std::pair<R, R> best_end(R a, R fa, R b, R fb) noexcept {
            const MaskOf<R> take_b = abs(fb) < abs(fa);
            return {select(take_b, b, a), select(take_b, fb, fa)};
        }

        template<Real R>
        [[nodiscard]] VX_INLINE R quiet_nan() noexcept {
            return R(std::numeric_limits<double>::quiet_NaN());
        }

    } // namespace detail

    // ---- Bisection -------------------------------------------------------------------------------------------------

    /// Bisection on a sign change of `f` between `lo` and `hi` (either order, either sign at either end). Each step
    /// halves the bracket. A NaN of `f` at a midpoint counts as the positive side (Vector's convention, `!(f < 0)`), so
    /// a lane never stalls on it.
    template<Real R, class F>
        requires detail::RootFunction<F, R>
    [[nodiscard]] RootResult<R> bisect(F&& f, R lo, R hi, const RootOptions& o = {}) {
        R a = lo, b = hi;
        R fa = f(a), fb = f(b);
        const MaskOf<R> bad = detail::no_sign_change(fa, fb);
        // Orient so that the `a` end is where f is negative (or zero).
        const MaskOf<R> flip = fa > R(0.0);
        const R sg = select(flip, R(-1.0), R(1.0));
        fa = fa * sg;
        fb = fb * sg;
        auto [x, fx] = detail::best_end(a, fa, b, fb);
        MaskOf<R> done = bad || (fa == R(0.0)) || (fb == R(0.0)) || detail::bracket_settled(a, b, x, o);
        int it = 0;
        while (!all_of(done) && it < o.max_iterations) {
            const R mid = R(0.5) * a + R(0.5) * b;
            const R fm = f(mid) * sg;
            ++it;
            const MaskOf<R> below = fm < R(0.0);
            const MaskOf<R> move_a = !done && below;
            const MaskOf<R> move_b = !done && !below;
            a = select(move_a, mid, a);
            fa = select(move_a, fm, fa);
            b = select(move_b, mid, b);
            fb = select(move_b, fm, fb);
            const auto best = detail::best_end(a, fa, b, fb);
            x = select(done, x, best.first);
            fx = select(done, fx, best.second);
            done = done || (fm == R(0.0)) || detail::bracket_settled(a, b, x, o);
        }
        const MaskOf<R> converged = done && !bad;
        const R nan = detail::quiet_nan<R>();
        return {select(bad, nan, x), select(bad, nan, fx * sg), converged, it};
    }

    // ---- Brent -----------------------------------------------------------------------------------------------------

    /// Brent's method (R. P. Brent, "Algorithms for Minimization without Derivatives", 1973, chapter 4; the `zeroin`
    /// of Netlib): inverse quadratic interpolation or the secant step when it stays well inside the bracket and keeps
    /// shrinking, bisection otherwise. Never needs more than about the square of bisection's evaluations, usually
    /// superlinear. The steps are those of `zeroin`, with the tolerance `tol1 = rel_tolerance * |b| +
    /// abs_tolerance / 2`.
    template<Real R, class F>
        requires detail::RootFunction<F, R>
    [[nodiscard]] RootResult<R> brent(F&& f, R lo, R hi, const RootOptions& o = {}) {
        R a = lo, b = hi;
        R fa = f(a), fb = f(b);
        const MaskOf<R> bad = detail::no_sign_change(fa, fb);
        R c = a, fc = fa;
        R d = b - a, e = d;
        MaskOf<R> done = bad;
        int it = 0;
        const R half_abs(0.5 * o.abs_tolerance);
        const R rel(o.rel_tolerance);
        while (true) {
            // Keep the root between b and c, and b the end with the smaller |f|.
            const MaskOf<R> same_side = ((fb > R(0.0)) && (fc > R(0.0))) || ((fb < R(0.0)) && (fc < R(0.0)));
            const MaskOf<R> reset = !done && same_side;
            c = select(reset, a, c);
            fc = select(reset, fa, fc);
            d = select(reset, b - a, d);
            e = select(reset, b - a, e);
            const MaskOf<R> swap = !done && (abs(fc) < abs(fb));
            const R a1 = select(swap, b, a), fa1 = select(swap, fb, fa);
            const R b1 = select(swap, c, b), fb1 = select(swap, fc, fb);
            const R c1 = select(swap, b, c), fc1 = select(swap, fb, fc);
            a = a1;
            fa = fa1;
            b = b1;
            fb = fb1;
            c = c1;
            fc = fc1;

            const R tol1 = fma(rel, abs(b), half_abs);
            const R xm = R(0.5) * (c - b);
            const R mid = R(0.5) * b + R(0.5) * c;
            done = done || !(abs(xm) > tol1) || (fb == R(0.0)) || (mid == b) || (mid == c);
            if (all_of(done) || it >= o.max_iterations) {
                break;
            }

            // The interpolation step: secant when a == c, inverse quadratic otherwise.
            const R s = fb / fa;
            const MaskOf<R> secant = a == c;
            const R q0 = fa / fc;
            const R r0 = fb / fc;
            const R p_secant = R(2.0) * xm * s;
            const R q_secant = R(1.0) - s;
            const R p_iqi = s * (R(2.0) * xm * q0 * (q0 - r0) - (b - a) * (r0 - R(1.0)));
            const R q_iqi = (q0 - R(1.0)) * (r0 - R(1.0)) * (s - R(1.0));
            R p = select(secant, p_secant, p_iqi);
            R q = select(secant, q_secant, q_iqi);
            const MaskOf<R> pos = p > R(0.0);
            q = select(pos, -q, q);
            p = abs(p);
            const MaskOf<R> try_interp = (abs(e) >= tol1) && (abs(fa) > abs(fb));
            const R bound = min(R(3.0) * xm * q - abs(tol1 * q), abs(e * q));
            const MaskOf<R> accept = try_interp && (R(2.0) * p < bound);
            const R e_new = select(accept, d, xm);
            const R d_new = select(accept, p / q, xm);
            const MaskOf<R> live = !done;
            e = select(live, e_new, e);
            d = select(live, d_new, d);
            a = select(live, b, a);
            fa = select(live, fb, fa);
            const R step = select(abs(d) > tol1, d, copysign(tol1, xm));
            b = select(live, b + step, b);
            const R fnew = f(b);
            ++it;
            fb = select(live, fnew, fb);
        }
        const R nan = detail::quiet_nan<R>();
        return {select(bad, nan, b), select(bad, nan, fb), done && !bad, it};
    }

    // ---- Chandrupatla ----------------------------------------------------------------------------------------------

    /// Chandrupatla's method (T. R. Chandrupatla, "A new hybrid quadratic/bisection algorithm for finding the zero of a
    /// nonlinear function without using derivatives", Advances in Engineering Software 28(3), 1997; the form in P. O.
    /// J. Scherer, "Computational Physics", 2nd ed., 2013, section 6.1.7): inverse quadratic interpolation through the
    /// last three points when the test of the paper says the function is close enough to quadratic there
    /// (`phi^2 < xi` and `(1 - phi)^2 < 1 - xi`), bisection otherwise, and the step kept at least the tolerance away
    /// from both ends. It is as fast as Brent's method on smooth functions and has one decision per step, which is why
    /// SciPy's elementwise (vectorised) root finder uses it; that is also what suits lanes.
    ///
    /// A lane settles when the bracket before the last step was narrower than twice the tolerance (`abs_tolerance + 2
    /// rel_tolerance |x|`), when f is exactly 0, or when no double lies strictly between the ends.
    template<Real R, class F>
        requires detail::RootFunction<F, R>
    [[nodiscard]] RootResult<R> chandrupatla(F&& f, R lo, R hi, const RootOptions& o = {}) {
        // a: the newest point, b: the other end of the bracket, c: the point dropped last.
        R b = lo, a = hi;
        R fb = f(b), fa = f(a);
        const MaskOf<R> bad = detail::no_sign_change(fa, fb);
        R c = a, fc = fa;
        auto [x, fx] = detail::best_end(a, fa, b, fb);
        MaskOf<R> done = bad || (fa == R(0.0)) || (fb == R(0.0));
        R t(0.5);
        int it = 0;
        while (!all_of(done) && it < o.max_iterations) {
            const R xt = fma(t, b - a, a);
            const R ft = f(xt);
            ++it;
            const MaskOf<R> live = !done;
            const MaskOf<R> same = ((ft > R(0.0)) && (fa > R(0.0))) || ((ft < R(0.0)) && (fa < R(0.0)));
            // Same sign as a: a is dropped (c = a). Otherwise b is dropped and a becomes the other end.
            const R c1 = select(same, a, b), fc1 = select(same, fa, fb);
            const R b1 = select(same, b, a), fb1 = select(same, fb, fa);
            c = select(live, c1, c);
            fc = select(live, fc1, fc);
            b = select(live, b1, b);
            fb = select(live, fb1, fb);
            a = select(live, xt, a);
            fa = select(live, ft, fa);

            const auto best = detail::best_end(a, fa, b, fb);
            x = select(live, best.first, x);
            fx = select(live, best.second, fx);
            const R tol = fma(R(2.0 * o.rel_tolerance), abs(x), R(o.abs_tolerance));
            const R tlim = tol / abs(b - c);
            const R mid = R(0.5) * a + R(0.5) * b;
            done = done || (fx == R(0.0)) || (tlim > R(0.5)) || (mid == a) || (mid == b);

            // The next step: inverse quadratic interpolation where the test holds, bisection otherwise.
            const R xi = (a - b) / (c - b);
            const R phi = (fa - fb) / (fc - fb);
            const MaskOf<R> quadratic = (phi * phi < xi) && ((R(1.0) - phi) * (R(1.0) - phi) < R(1.0) - xi);
            const R t_iqi = fa / (fb - fa) * fc / (fb - fc) + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb);
            const R t_new = min(max(select(quadratic, t_iqi, R(0.5)), tlim), R(1.0) - tlim);
            t = select(done, t, t_new);
        }
        const R nan = detail::quiet_nan<R>();
        return {select(bad, nan, x), select(bad, nan, fx), done && !bad, it};
    }

    // ---- ITP -------------------------------------------------------------------------------------------------------

    /// The ITP method (I. F. D. Oliveira and R. H. C. Takahashi, "An Enhancement of the Bisection Method Average
    /// Performance Preserving Minmax Optimality", ACM TOMS 47(1), 2020): a regula falsi point, truncated toward the
    /// midpoint and projected into a ball around it whose radius shrinks like bisection's. It never takes more than
    /// one evaluation more than bisection would (n0 = 1), and converges superlinearly on smooth functions. kappa1 =
    /// 0.2 / (hi - lo), kappa2 = 2, with the truncation floored at half the settling tolerance (below).
    ///
    /// The projection radius is the paper's with `eps 2^(n_max - j)` replaced by `(b0 - a0) 2^(n0 - 1 - j)`: the same
    /// guarantee (the bracket after j steps is no wider than `(b0 - a0) 2^(n0 - j)`), with no logarithm to round.
    template<Real R, class F>
        requires detail::RootFunction<F, R>
    [[nodiscard]] RootResult<R> itp(F&& f, R lo, R hi, const RootOptions& o = {}) {
        // Order the ends, then orient so that f(a) <= 0 <= f(b).
        const MaskOf<R> swap = hi < lo;
        R a = select(swap, hi, lo), b = select(swap, lo, hi);
        R fa = f(a), fb = f(b);
        const MaskOf<R> bad = detail::no_sign_change(fa, fb);
        const MaskOf<R> flip = (fa > R(0.0)) || (fb < R(0.0));
        const R sg = select(flip, R(-1.0), R(1.0));
        fa = fa * sg;
        fb = fb * sg;
        const R w0 = b - a;
        const R kappa1 = R(0.2) / w0;
        R radius_ref = R(2.0) * w0; // (b0 - a0) 2^(n0 - j) with n0 = 1, halved each step; r_j = (radius_ref - w) / 2
        auto [x, fx] = detail::best_end(a, fa, b, fb);
        MaskOf<R> done = bad || (fa == R(0.0)) || (fb == R(0.0)) || detail::bracket_settled(a, b, x, o);
        int it = 0;
        while (!all_of(done) && it < o.max_iterations) {
            const R w = b - a;
            const R xh = R(0.5) * a + R(0.5) * b;
            const R r = R(0.5) * (radius_ref - w);
            // The truncation: kappa1 w^2, but never less than half the settling tolerance. Without that floor, once
            // kappa1 w^2 falls below an ulp of x the step stops crossing the root and only the projection shrinks the
            // bracket (bisection's count: 49 evaluations instead of 7 on Wallis's cubic at the default tolerance).
            // The projection below still bounds the step, so the guarantee is unchanged.
            const R tol = fma(R(2.0 * o.rel_tolerance), abs(xh), R(o.abs_tolerance));
            const R delta = max(kappa1 * w * w, R(0.5) * tol);
            // Interpolation: the regula falsi point (fa <= 0 <= fb, so the denominator is positive).
            const R xf = a - fa * (w / (fb - fa));
            // Truncation toward the midpoint.
            const R diff = xh - xf;
            const R sigma = select(diff > R(0.0), R(1.0), select(diff < R(0.0), R(-1.0), R(0.0)));
            const R xt = select(delta <= abs(diff), fma(sigma, delta, xf), xh);
            // Projection into the ball of radius r around the midpoint.
            const R xi = select(abs(xt - xh) <= r, xt, fnma(sigma, r, xh));
            const R fi = f(xi) * sg;
            ++it;
            const MaskOf<R> zero = fi == R(0.0);
            const MaskOf<R> below = fi < R(0.0);
            const MaskOf<R> live = !done;
            const MaskOf<R> move_a = live && (below || zero);
            const MaskOf<R> move_b = live && (!below || zero);
            a = select(move_a, xi, a);
            fa = select(move_a, fi, fa);
            b = select(move_b, xi, b);
            fb = select(move_b, fi, fb);
            radius_ref = select(live, R(0.5) * radius_ref, radius_ref);
            const auto best = detail::best_end(a, fa, b, fb);
            x = select(done, x, best.first);
            fx = select(done, fx, best.second);
            done = done || zero || detail::bracket_settled(a, b, x, o);
        }
        const R nan = detail::quiet_nan<R>();
        return {select(bad, nan, x), select(bad, nan, fx * sg), done && !bad, it};
    }

    // ---- Newton inside a bracket -----------------------------------------------------------------------------------

    /// Newton's method kept inside a bracket (the `rtsafe` scheme of Numerical Recipes, 3rd ed., section 9.4): a
    /// Newton step from the last point, replaced by bisection when it leaves the bracket, when the slope is zero or
    /// not finite, or when it does not at least halve the step before last. The bracket shrinks at every
    /// evaluation, so the method cannot diverge. `x0` is the first point (default: the midpoint); it is moved to the
    /// midpoint when outside the bracket.
    ///
    /// A lane settles when the Newton step is within the tolerance (`abs_tolerance + 2 rel_tolerance |x|`), when
    /// `f(x) == 0`, or when the bracket settles; `x` is the last point evaluated, so `fx` and `slope` belong to it.
    template<Real R, class F>
        requires detail::JetFunction<F, R>
    [[nodiscard]] NewtonResult<R> newton_bracketed(F&& f, R lo, R hi, R x0, const RootOptions& o = {}) {
        const MaskOf<R> swap = hi < lo;
        R a = select(swap, hi, lo), b = select(swap, lo, hi);
        const Jet<R> ja = f(a), jb = f(b);
        R fa = ja.value, fb = jb.value;
        const MaskOf<R> bad = detail::no_sign_change(fa, fb);
        const MaskOf<R> flip = (fa > R(0.0)) || (fb < R(0.0));
        const R sg = select(flip, R(-1.0), R(1.0));
        R x = select((x0 > a) && (x0 < b), x0, R(0.5) * a + R(0.5) * b);
        R dx_old = b - a, dx = dx_old;
        Jet<R> jx = f(x);
        R fx = jx.value * sg, slope = jx.slope * sg;
        int it = 1;
        MaskOf<R> done = bad || (fx == R(0.0));
        while (!all_of(done) && it < o.max_iterations) {
            // The bracket keeps f(a) <= 0 <= f(b) in the oriented sign.
            const MaskOf<R> below = fx < R(0.0);
            const MaskOf<R> live = !done;
            a = select(live && below, x, a);
            b = select(live && !below, x, b);
            const R newton = x - fx / slope;
            const MaskOf<R> inside = (newton > a) && (newton < b);
            const MaskOf<R> fast = abs(R(2.0) * fx) <= abs(dx_old * slope);
            const MaskOf<R> use_newton = inside && fast;
            const R mid = R(0.5) * a + R(0.5) * b;
            const R next = select(use_newton, newton, mid);
            dx_old = select(live, dx, dx_old);
            dx = select(live, next - x, dx);
            const R tol = fma(R(2.0 * o.rel_tolerance), abs(x), R(o.abs_tolerance));
            const MaskOf<R> small_step = use_newton && !(abs(next - x) > tol);
            done = done || small_step || detail::bracket_settled(a, b, x, o);
            if (all_of(done)) {
                break;
            }
            const MaskOf<R> step = !done;
            const R xs = select(step, next, x);
            const Jet<R> js = f(xs);
            ++it;
            x = xs;
            fx = select(step, js.value * sg, fx);
            slope = select(step, js.slope * sg, slope);
            done = done || (fx == R(0.0));
        }
        const R nan = detail::quiet_nan<R>();
        return {select(bad, nan, x), select(bad, nan, fx * sg), select(bad, nan, slope * sg), done && !bad, it};
    }

    /// `newton_bracketed` from the midpoint.
    template<Real R, class F>
        requires detail::JetFunction<F, R>
    [[nodiscard]] NewtonResult<R> newton_bracketed(F&& f, R lo, R hi, const RootOptions& o = {}) {
        return newton_bracketed(std::forward<F>(f), lo, hi, R(0.5) * lo + R(0.5) * hi, o);
    }

} // namespace math
VX_TARGET_END
