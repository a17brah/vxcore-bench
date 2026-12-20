#pragma once

/// The bivariate normal distribution function, `bvn_cdf_core`: Genz's method (A. Genz, "Numerical computation of
/// rectangular bivariate and trivariate normal and t probabilities", Stat. Comput. 14, 2004; his Fortran BVNU, after
/// Drezner and Wesolowsky 1990), written for batches. Vector's `bvn_upper` (math/normal_orthant.hpp at 6871d591) and
/// the old vxsimd's `bivariate_normal_cdf` are both this method; this is a new implementation on the kernel backend.

#include "vx/math/kernels/bvn_tables.hpp"
#include "vx/math/kernels/cores.hpp"

VX_TARGET_BEGIN
namespace math::kernels {

    /// The sum over the nodes of Genz's formula for |rho| < 0.925, with the rule of `N` points: with
    /// theta = asr (1 +- x_i) / 2 and s = sin(theta), the sum of w_i exp((s h k - (h^2 + k^2) / 2) / (1 - s^2)), the
    /// integrand of Sheppard's formula in t = asin(rho) at the nodes of the rule on [0, asin(rho)]. |theta| <= asin(0.925)
    /// = 1.18, inside the domain of `sin_poly` (|d| <= pi/2), so the sine needs no reduction; the exponent is never positive (|s h k| <= (h^2 + k^2) / 2), and
    /// 1 - s^2 >= 0.144 has no cancellation.
    template<int N, ArithBackend B>
    VX_INLINE typename B::val bvn_low_sum(B b, const double* xg, const double* wg, typename B::val half_asr,
                                          typename B::val hk, typename B::val hs) {
        auto acc = b.k(0.0);
        const auto one = b.k(1.0);
        for (int i = 0; i < N / 2; ++i) {
            const auto xi = b.k(xg[i]);
            const auto wi = b.k(wg[i]);
            for (int sgn = 0; sgn < 2; ++sgn) {
                const auto th = b.fma(half_asr, sgn ? b.neg(xi) : xi, half_asr);
                const auto sn = sin_poly<false>(b, b.pool(trig_pool), th, b.mul(th, th));   // |th| < pi/2: no reduction
                const auto e  = exp_core<B>(b, b.div(b.fma(sn, hk, b.neg(hs)), b.fma(b.neg(sn), sn, one)));
                acc = b.fma(wi, e, acc);
            }
        }
        return acc;
    }

    /// Genz's formula for 0.925 <= |rho| < 1, without the term of the limit |rho| = 1 (the caller adds it): the
    /// expansion of the integrand in powers of 1 - rho^2 about its singular point, integrated in closed form, plus the
    /// remainder by the 20-point rule. `kk` is k with the sign of rho, `hk` = h kk. As in BVNU, a term whose exponent
    /// is below -100 is zero, and so is the term in e^(-hk/2) where -hk >= 100 (there they are skipped, here selected
    /// away, which also discards the infinities the discarded lanes compute). `as` = 1 - rho^2 > 0.
    template<ArithBackend B>
    VX_INLINE typename B::val bvn_high(B b, typename B::val h, typename B::val kk, typename B::val hk,
                                       typename B::val as) {
        namespace P = poly::bvn_;
        const auto zero = b.k(0.0), one = b.k(1.0), lim = b.k(-100.0);
        const auto a  = b.sqrt(as);
        const auto dk = b.sub(h, kk);
        const auto bs = b.mul(dk, dk);
        const auto c  = b.mul(b.sub(b.k(4.0), hk), b.k(0.125));
        const auto d  = b.mul(b.sub(b.k(12.0), hk), b.k(0.0625));
        const auto cd = b.mul(c, d);
        // a e^(-(bs/as + hk)/2) (1 - c (bs - as)(1 - d bs/5)/3 + c d as^2/5)
        const auto e1 = b.mul(b.k(-0.5), b.add(b.div(bs, as), hk));
        const auto d5 = b.fma(b.mul(d, bs), b.k(-0.2), one);                       // 1 - d bs / 5
        const auto p1 = b.fma(b.mul(b.mul(cd, as), as), b.k(0.2),
                              b.fma(b.mul(c, b.sub(bs, as)), b.mul(d5, b.k(-1.0 / 3.0)), one));
        const auto t1 = b.select_lt(lim, e1, b.mul(b.mul(a, exp_core<B>(b, e1)), p1), zero);
        // e^(-hk/2) sqrt(2 pi) Phi(-|h - kk| / a) |h - kk| (1 - c bs (1 - d bs / 5) / 3)
        const auto bb = b.abs(dk);
        const auto nh = b.mul(b.k(-0.5), hk);
        const auto p2 = b.fma(b.mul(c, bs), b.mul(d5, b.k(-1.0 / 3.0)), one);
        const auto t2 = b.mul(b.mul(exp_core<B>(b, nh), b.k(P::sqrt_2pi)),
                              b.mul(b.mul(normal_cdf_core<B>(b, b.neg(b.div(bb, a))), bb), p2));
        auto v = b.sub(t1, b.select_lt(nh, b.k(50.0), t2, zero));                // BVNU: only where -hk < 100
        // The remainder: sum of (a/2) w_i e^(-(bs/x^2 + hk)/2) (e^(-hk x^2 / (2 (1 + r)^2)) / r - (1 + c x^2 (1 + d x^2)))
        // over x = (a/2)(1 +- x_i), r = sqrt(1 - x^2). (1 - r) / (1 + r) = x^2 / (1 + r)^2, which BVNU writes with a
        // cancellation.
        const auto ah = b.mul(a, b.k(0.5));
        for (int i = 0; i < 10; ++i) {
            const auto xi = b.k(P::x20[i]);
            const auto wi = b.mul(ah, b.k(P::w20[i]));
            for (int sgn = 0; sgn < 2; ++sgn) {
                const auto t  = b.fma(ah, sgn ? b.neg(xi) : xi, ah);
                const auto xs = b.mul(t, t);
                const auto e3 = b.mul(b.k(-0.5), b.add(b.div(bs, xs), hk));
                if (!b.any_lt(lim, e3)) continue;                                // a term every lane discards
                const auto rs = b.sqrt(b.fma(b.neg(t), t, one));
                const auto op = b.add(one, rs);
                const auto ex = exp_core<B>(b, b.div(b.mul(nh, xs), b.mul(op, op)));
                const auto br = b.sub(b.div(ex, rs), b.fma(b.mul(c, xs), b.fma(d, xs, one), one));
                v = b.select_lt(lim, e3, b.fma(b.mul(wi, exp_core<B>(b, e3)), br, v), v);
            }
        }
        return b.mul(v, b.k(-P::inv_2pi));
    }

    /// P(X <= x, Y <= y) for a standard bivariate normal (X, Y) of correlation rho: Genz's method (BVNU, Stat. Comput.
    /// 14, 2004), with h = -x, k = -y. For |rho| < 0.925, Phi(x) Phi(y) plus Sheppard's integral over [0, asin(rho)] by
    /// the Gauss-Legendre rule of 6 points below |rho| = 0.3, 12 below 0.75 and 20 above; for 0.925 <= |rho| < 1, the
    /// expansion about rho = +-1 (`bvn_high`) plus its limit, Phi(min(x, y)) for rho > 0 and max(0, Phi(x) - Phi(-y))
    /// for rho < 0, which is the whole value at |rho| = 1. Each part runs only when some lane needs it (`any_lt`), and
    /// each lane takes its own part, so a lane's result does not depend on its neighbours.
    ///
    /// Error: 2.4e-16 absolute at most on the 1500 points of tests/ref/bvn.txt (tests/vx/test_bivariate.cpp), Genz's
    /// design accuracy. The bound is absolute: at p >= 1e-3 the relative error is up to 1.1e-14, and a result far in
    /// a tail has fewer correct digits, as with Genz's code.
    ///
    /// Domain: x and y any double, |rho| <= 1. x and y are clamped to [-39, 39], beyond which every term is 0 or 1 in
    /// double, so the infinities give the limits (Phi2(+inf, y) = Phi(y), Phi2(-inf, y) = 0). The result is clamped to
    /// [0, 1]. NaN in any argument, or |rho| > 1, gives NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val bvn_cdf_core(B b, typename B::val x, typename B::val y, typename B::val rho) {
        namespace P = poly::bvn_;
        const auto zero = b.k(0.0), one = b.k(1.0), big = b.k(2.0);
        const auto c39 = b.k(39.0), m39 = b.k(-39.0);
        const auto xc = b.min(b.max(x, m39), c39);
        const auto yc = b.min(b.max(y, m39), c39);
        const auto h = b.neg(xc), k = b.neg(yc);
        const auto ar = b.abs(rho);
        const auto hk = b.mul(h, k);
        const auto px = normal_cdf_core<B>(b, xc), py = normal_cdf_core<B>(b, yc);

        // |rho| < 0.925: Phi(x) Phi(y) + asin(rho) / (4 pi) * the sum of the rule of the lane's interval.
        auto out = zero;
        if (b.any_lt(ar, b.k(0.925))) {
            const auto asr = asin_core<B>(b, b.min(b.max(rho, b.k(-0.925)), b.k(0.925)));
            const auto half_asr = b.mul(asr, b.k(0.5));
            const auto hs = b.mul(b.fma(h, h, b.mul(k, k)), b.k(0.5));
            auto sum = zero;
            if (b.any_lt(ar, b.k(0.3)))
                sum = b.select_lt(ar, b.k(0.3), bvn_low_sum<6, B>(b, P::x6, P::w6, half_asr, hk, hs), sum);
            const auto a12 = b.select_lt(ar, b.k(0.3), big, ar);                // the lanes in [0.3, 0.75) keep |rho|
            if (b.any_lt(a12, b.k(0.75)))
                sum = b.select_lt(a12, b.k(0.75), bvn_low_sum<12, B>(b, P::x12, P::w12, half_asr, hk, hs), sum);
            const auto a20 = b.select_lt(ar, b.k(0.75), big, ar);               // the lanes in [0.75, 0.925)
            if (b.any_lt(a20, b.k(0.925)))
                sum = b.select_lt(a20, b.k(0.925), bvn_low_sum<20, B>(b, P::x20, P::w20, half_asr, hk, hs), sum);
            out = b.fma(sum, b.mul(asr, b.k(P::inv_4pi)), b.mul(px, py));
        }

        // |rho| >= 0.925 (and NaN, whose result is replaced below).
        const auto hi_lane = b.select_lt(ar, b.k(0.925), one, b.k(-1.0));
        if (b.any_lt(hi_lane, zero)) {
            const auto kk  = b.select_lt(rho, zero, yc, k);                     // k with the sign of rho
            const auto hkk = b.mul(h, kk);
            const auto as  = b.mul(b.sub(one, ar), b.add(one, ar));
            const auto inner = b.select_lt(ar, one, bvn_high<B>(b, h, kk, hkk, b.select_lt(ar, one, as, one)), zero);
            // rho > 0: Phi(-max(h, k)) + inner; rho < 0: max(0, Phi(x) - Phi(-y)) - inner.
            const auto lim_pos = normal_cdf_core<B>(b, b.neg(b.max(h, kk)));
            // Phi(x) - Phi(-y) = Phi(y) - Phi(-x): for x > 0 the second form, whose terms are not both next to 1 (the
            // first lost up to 3e-14 relative at a result of 1e-3).
            const auto lim_d = b.select_lt(zero, xc, b.sub(py, normal_cdf_core<B>(b, h)),
                                           b.sub(px, normal_cdf_core<B>(b, b.neg(yc))));
            const auto lim_neg = b.max(lim_d, zero);
            const auto hv = b.select_lt(zero, rho, b.add(lim_pos, inner), b.sub(lim_neg, inner));
            out = b.select_lt(hi_lane, zero, hv, out);
        }

        out = b.min(b.max(out, zero), one);
        // NaN for a NaN argument or |rho| > 1. `select_lt(v, inf, 0, select_lt(-inf, v, 0, NaN))` is 0 for any v but NaN.
        const auto inf = b.k(std::numeric_limits<double>::infinity()), nan = b.k(std::numeric_limits<double>::quiet_NaN());
        const auto ninf = b.neg(inf);
        const auto okx = b.select_lt(x, inf, zero, b.select_lt(ninf, x, zero, nan));
        const auto oky = b.select_lt(y, inf, zero, b.select_lt(ninf, y, zero, nan));
        out = b.add(b.add(out, okx), oky);
        return b.select_lt(b.k(1.0), ar, nan, b.select_lt(ar, b.k(2.0), out, nan));
    }

} // namespace math::kernels
VX_TARGET_END
