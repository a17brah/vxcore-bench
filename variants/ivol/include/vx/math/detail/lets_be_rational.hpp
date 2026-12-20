#pragma once

// ======================================================================================
// Copyright © 2013-2024 Peter Jäckel.
//
// Permission to use, copy, modify, and distribute this software is freely granted,
// provided that this notice is preserved.
//
// WARRANTY DISCLAIMER
// The Software is provided "as is" without warranty of any kind, either express or implied,
// including without limitation any implied warranties of condition, uninterrupted use,
// merchantability, fitness for a particular purpose, or non-infringement.
// ======================================================================================

/// Core algorithms of Peter Jaeckel's "Let's Be Rational" (2024 reference, revision 1520):
///   - Delbourgo-Gregory shape-preserving rational cubic interpolation (rationalcubic.cpp)
///   - Normalised Black in three regions: asymptotic expansion, small-t Taylor with Y'(h),
///     and Cody erfc/erfcx (lets_be_rational.cpp lines 293-639)
///   - Four-branch initial guesses with univariate rational approximations for b_l/b_max
///     and b_u/b_max (lets_be_rational.cpp lines 676-1012)
///   - Householder(3) and Householder(4) iterations (lets_be_rational.cpp lines 1086-1518)
///   - Not in the reference: a tabulated initial guess (lbr_guess_tables.hpp, from tools/ref/gen_lbr_guess.py),
///     within 2.2e-5 of the solution for 1e-14 <= |x| <= 1000, after which one Householder(3) step suffices
///     (Householder(4) where theta_x < -190 in the lowest branch and < -580 in the highest, as in the reference)
///
/// Every function has one body over `vx::Real`. A choice between formulas is a mask: each formula is evaluated only
/// when some lane needs it (`any_of`) on inputs replaced by harmless values in the other lanes, and blended with
/// `select`. On a `double` the mask is a `bool`, so the same code is a branch, and a lane of a batch gives the bits of
/// the `double` call with its inputs.
///
/// Every Horner chain and product-plus-sum uses explicit vx::fma because vxcore compiles
/// with -ffp-contract=off (whereas the reference was tuned with -Ofast contraction).
///
/// Math-function accuracy notes:
///   - `detail::lbr_exp` (Tang N = 128 split table; see lbr_accurate.hpp): drives b_max = exp(0.5 * theta_x),
///     normalised_vega, and Cody's split exponential.
///   - `detail::lbr_log` (Tang N = 128 table; see lbr_accurate.hpp): drives ln_beta and ln(bx) in the lowest
///     branch, and ln(beta_bar/b_bar) in the highest branch. In the lowest branch the residual ln(beta) - ln(b) is
///     compensated (see iterate_lowest_branch): ln(beta / bx) as hi + lo plus the remainder of the division, and
///     (h^2 + t^2) / 2 from exact products.
///   - `detail::normalised_intrinsic`: 2 * sinh(theta_x / 2) for ITM -> OTM mapping.
///   - `math::cbrt` (2.38 ULP, docs/kernel_perf_guide.md section 9): used only in inverse_f_lower_map for the
///     initial guess, where 1e-4 accuracy suffices before Householder iteration.

#include "vx/math.hpp"
#include "vx/math/detail/erfcx.hpp"
#include "vx/math/detail/inverse_normal_pj.hpp"
#include "vx/math/detail/lbr_accurate.hpp"
#include "vx/math/detail/lbr_guess_tables.hpp"
#include "vx/simd/real.hpp"

#include <array>
#include <limits>
#include <tuple>

VX_TARGET_BEGIN
namespace math::detail {

    // Mathematical constants (matching lets_be_rational.cpp lines 52-66 and normaldistribution.h).
    inline constexpr double k_lbr_sqrt_two = 1.4142135623730950488016887242096980785696718753769;
    inline constexpr double k_lbr_inv_sqrt_two = 0.70710678118654752440084436210484903928483593768847;
    inline constexpr double k_lbr_sqrt_two_pi = 2.5066282746310005024157652848110452530069867406099;
    inline constexpr double k_lbr_inv_sqrt_two_pi = 0.39894228040143267793994605993438186847585863116493;
    inline constexpr double k_lbr_two_over_sqrt_two_pi = 0.79788456080286535587989211986876373695171726232987;
    inline constexpr double k_lbr_ln_two_pi = 1.8378770664093454835606594728112352797227949472756;
    inline constexpr double k_lbr_two_pi = 6.283185307179586476925286766559005768394338798750;
    inline constexpr double k_lbr_sqrt_pi_over_two = 1.253314137315500251207882642405522626503493370305;
    inline constexpr double k_lbr_sqrt_three = 1.732050807568877293527446341505872366942805253810;
    inline constexpr double k_lbr_sqrt_one_over_three = 0.577350269189625764509148780501957455647601751270;
    inline constexpr double k_lbr_two_pi_over_sqrt_27 = 1.209199576156145233729385505094770488189377498728;
    inline constexpr double k_lbr_sqrt_three_over_cbrt_two_pi = 0.938643487427383566075051356115075878414688769574;
    inline constexpr double k_lbr_pi_over_six = 0.523598775598298873077107230546583814032861566563;

    inline constexpr double k_lbr_dbl_epsilon = std::numeric_limits<double>::epsilon();
    inline constexpr double k_lbr_dbl_min = std::numeric_limits<double>::min();
    inline constexpr double k_lbr_dbl_max = std::numeric_limits<double>::max();
    // sqrt(DBL_EPSILON) = 2^-26, sqrt(DBL_MAX) = 1.3407807929942596e154
    inline constexpr double k_lbr_sqrt_dbl_epsilon = 1.490116119384765625e-8;
    inline constexpr double k_lbr_sqrt_dbl_min = 1.4916681462400413e-154;
    inline constexpr double k_lbr_sqrt_dbl_max = 1.3407807929942596e154;
    // 2 * DBL_EPSILON^(1/16) = 2 * 2^(-52/16) = 2^(-9/4)
    inline constexpr double k_lbr_tau = 0.21022410381342862994286289811432;
    inline constexpr double k_lbr_eta = -13.0;
    inline constexpr int k_lbr_max_iterations = 2;

    inline constexpr double k_lbr_below_intrinsic = -k_lbr_dbl_max;
    inline constexpr double k_lbr_above_maximum = k_lbr_dbl_max;

    /// Every lane set: `true` on a `double`.
    template<Real R>
    [[nodiscard]] VX_INLINE MaskOf<R> all_lanes() noexcept {
        return !MaskOf<R>{};
    }

    // -------------------------------------------------------------------------
    // Delbourgo-Gregory rational cubic interpolation (rationalcubic.cpp)
    // -------------------------------------------------------------------------

    inline constexpr double k_rc_min_param = -(1.0 - k_lbr_sqrt_dbl_epsilon);
    inline constexpr double k_rc_max_param = 2.0 / (k_lbr_dbl_epsilon * k_lbr_dbl_epsilon);

    // Adapted from rationalcubic.cpp lines 39-55: the mean of y_l and y_r when x_l == x_r, linear interpolation when
    // r >= k_rc_max_param, else formula (2.4) divided by formula (2.5) of Delbourgo & Gregory (1985).
    template<Real R>
    [[nodiscard]] VX_INLINE R rational_cubic_interpolation(const R& x, const R& x_l, const R& x_r, const R& y_l,
                                                        const R& y_r, const R& d_l, const R& d_r, const R& r) noexcept {
        const R h = x_r - x_l;
        const MaskOf<R> m_zero = abs(h) <= R(0.0);
        const R safe_h = select(m_zero, R(1.0), h);
        const R t = (x - x_l) / safe_h;
        const R omt = R(1.0) - t;
        const R t2 = t * t;
        const R omt2 = omt * omt;
        const R c_r = fma(-safe_h, d_r, r * y_r);
        const R c_l = fma(safe_h, d_l, r * y_l);
        const R num = fma(t2, fma(y_r, t, c_r * omt), omt2 * fma(c_l, t, y_l * omt));
        const R den = fma(r - R(3.0), t * omt, R(1.0));
        const R cubic = num / den;
        const R lin = fma(y_r, t, y_l * omt);
        const R out = select(r >= R(k_rc_max_param), lin, cubic);
        return select(m_zero, R(0.5) * (y_l + y_r), out);
    }

    // numerator / denominator, or the largest (smallest) control parameter of its sign when |denominator| <
    // DBL_MIN. Adapted from rationalcubic.cpp lines 57-79.
    template<Real R>
    [[nodiscard]] VX_INLINE R rc_control_param_ratio(const R& numerator, const R& denominator) noexcept {
        const MaskOf<R> m_zero = abs(denominator) < R(k_lbr_dbl_min);
        const R safe_den = select(m_zero, R(1.0), denominator);
        const R fallback = select(numerator > R(0.0), R(k_rc_max_param), R(k_rc_min_param));
        return select(m_zero, fallback, numerator / safe_den);
    }

    // Adapted from rationalcubic.cpp lines 81-102.
    template<Real R>
    [[nodiscard]] VX_INLINE R rc_minimum_control_param(const R& d_l, const R& d_r, const R& s,
                                                       bool prefer_shape_preservation) noexcept {
        const MaskOf<R> monotonic = (d_l * s >= R(0.0)) & (d_r * s >= R(0.0));
        const MaskOf<R> convex = (d_l <= s) & (s <= d_r);
        const MaskOf<R> concave = (d_l >= s) & (s >= d_r);
        const MaskOf<R> conv_conc = convex | concave;
        const MaskOf<R> any_shape = monotonic | conv_conc;

        const R d_r_m_d_l = d_r - d_l;
        const R d_r_m_s = d_r - s;
        const R s_m_d_l = s - d_l;

        const MaskOf<R> s_zero = abs(s) < R(k_lbr_dbl_min);
        const R r1_div = (d_r + d_l) / select(s_zero, R(1.0), s);
        const R r1_zero = prefer_shape_preservation ? R(k_rc_max_param) : R(-k_lbr_dbl_max);
        const R r1 = select(monotonic, select(s_zero, r1_zero, r1_div), R(-k_lbr_dbl_max));

        const MaskOf<R> d_zero = (abs(s_m_d_l) < R(k_lbr_dbl_min)) | (abs(d_r_m_s) < R(k_lbr_dbl_min));
        const R r2_div =
            max(abs(d_r_m_d_l / select(d_zero, R(1.0), d_r_m_s)), abs(d_r_m_d_l / select(d_zero, R(1.0), s_m_d_l)));
        const R r2_zero = prefer_shape_preservation ? R(k_rc_max_param) : R(-k_lbr_dbl_max);
        const R r2_else =
            prefer_shape_preservation ? select(monotonic, R(k_rc_max_param), R(-k_lbr_dbl_max)) : R(-k_lbr_dbl_max);
        const R r2 = select(conv_conc, select(d_zero, r2_zero, r2_div), r2_else);

        const R r_shape = max(R(k_rc_min_param), max(r1, r2));
        return select(any_shape, r_shape, R(k_rc_min_param));
    }

    // The control parameter that matches the second derivative at the left end, no smaller than the one that keeps
    // the shape. Adapted from rationalcubic.cpp lines 57-67 and 104-108.
    template<Real R>
    [[nodiscard]] VX_INLINE R convex_rc_control_param_left(const R& x_l, const R& x_r, const R& y_l, const R& y_r,
                                                           const R& d_l, const R& d_r, const R& second_deriv_l,
                                                           bool prefer_shape_preservation) noexcept {
        const R h = x_r - x_l;
        const R r = rc_control_param_ratio(fma(R(0.5) * h, second_deriv_l, d_r - d_l), (y_r - y_l) / h - d_l);
        const R r_min = rc_minimum_control_param(d_l, d_r, (y_r - y_l) / (x_r - x_l), prefer_shape_preservation);
        return max(r, r_min);
    }

    // The same at the right end. Adapted from rationalcubic.cpp lines 69-79 and 110-114.
    template<Real R>
    [[nodiscard]] VX_INLINE R convex_rc_control_param_right(const R& x_l, const R& x_r, const R& y_l, const R& y_r,
                                                            const R& d_l, const R& d_r, const R& second_deriv_r,
                                                            bool prefer_shape_preservation) noexcept {
        const R h = x_r - x_l;
        const R r = rc_control_param_ratio(fma(R(0.5) * h, second_deriv_r, d_r - d_l), d_r - (y_r - y_l) / h);
        const R r_min = rc_minimum_control_param(d_l, d_r, (y_r - y_l) / (x_r - x_l), prefer_shape_preservation);
        return max(r, r_min);
    }

    // -------------------------------------------------------------------------
    // Householder factors (lets_be_rational.cpp lines 146-149)
    // -------------------------------------------------------------------------

    template<Real R>
    [[nodiscard]] VX_INLINE R householder3_factor(const R& nu, const R& h2, const R& h3) noexcept {
        constexpr double k_one_sixth = 1.0 / 6.0;
        const R num = fma(R(0.5) * h2, nu, R(1.0));
        const R den = fma(nu, fma(h3 * nu, R(k_one_sixth), h2), R(1.0));
        return num / den;
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R householder4_factor(const R& nu, const R& h2, const R& h3, const R& h4) noexcept {
        constexpr double k_one_sixth = 1.0 / 6.0;
        constexpr double k_one_third = 1.0 / 3.0;
        constexpr double k_one_24th = 1.0 / 24.0;
        const R num = fma(nu, fma(nu * h3, R(k_one_sixth), h2), R(1.0));
        const R den =
            fma(nu, fma(nu, fma(h2 * h2, R(0.25), fma(nu * h4, R(k_one_24th), R(k_one_third) * h3)), R(1.5) * h2),
                R(1.0));
        return num / den;
    }

    // -------------------------------------------------------------------------
    // Region predicates (lets_be_rational.cpp lines 97-98)
    // -------------------------------------------------------------------------

    template<Real R>
    [[nodiscard]] VX_INLINE MaskOf<R> is_region_i(const R& theta_x, const R& s) noexcept {
        return (theta_x < s * R(k_lbr_eta)) &
               (fma(s, fma(R(0.5), s, R(-(k_lbr_tau + 0.5 + k_lbr_eta))), theta_x) < R(0.0));
    }

    template<Real R>
    [[nodiscard]] VX_INLINE MaskOf<R> is_region_ii(const R& theta_x, const R& s) noexcept {
        return (fma(s, s - R(2.0 * k_lbr_tau), -theta_x * R(1.0 / k_lbr_eta)) < R(0.0));
    }

    // -------------------------------------------------------------------------
    // Normalised vega helpers (lets_be_rational.cpp lines 538-589)
    // -------------------------------------------------------------------------

    template<Real R>
    [[nodiscard]] VX_INLINE R normalised_vega_core(const R& x, const R& s) noexcept {
        const R h = x / s;
        const R t = R(0.5) * s;
        return R(k_lbr_inv_sqrt_two_pi) * lbr_exp(R(-0.5) * fma(h, h, t * t));
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R inv_normalised_vega_core(const R& x, const R& s) noexcept {
        const R h = x / s;
        const R t = R(0.5) * s;
        return R(k_lbr_sqrt_two_pi) * lbr_exp(R(0.5) * fma(h, h, t * t));
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R ln_normalised_vega_core(const R& x, const R& s) noexcept {
        const R h = x / s;
        const R t = R(0.5) * s;
        return fma(R(-0.5), fma(h, h, t * t), R(-0.5 * k_lbr_ln_two_pi));
    }

    // -------------------------------------------------------------------------
    // Normalised Black Region I: asymptotic expansion (lets_be_rational.cpp lines 293-368)
    // -------------------------------------------------------------------------

    // Coefficient A_k(e) of the asymptotic expansion, k = 5..16 (lets_be_rational.cpp lines 302-318).
    template<Real R>
    [[nodiscard]] inline R asymptotic_coefficient(int k, const R& e) noexcept {
        switch (k) {
            case 16: {
                R v = fma(R(3.8379756792502125e17), e, R(2.0264511586441122e20));
                v = fma(v, e, R(1.57049964794918696e22));
                v = fma(v, e, R(4.25081904711579936e23));
                v = fma(v, e, R(5.32870530549159134e24));
                v = fma(v, e, R(3.55247020366106089e25));
                v = fma(v, e, R(1.36178024473674001e26));
                v = fma(v, e, R(3.1425697955463231e26));
                v = fma(v, e, R(4.47816195865351041e26));
                v = fma(v, e, R(3.98058840769200926e26));
                v = fma(v, e, R(2.19979885688242617e26));
                v = fma(v, e, R(7.42789224401858187e25));
                v = fma(v, e, R(1.48019591819210871e25));
                v = fma(v, e, R(1.63960163245895118e24));
                v = fma(v, e, R(9.10889795810528434e22));
                v = fma(v, e, R(2.09399953059891594e21));
                return fma(v, e, R(1.26653197415257012e19));
            }
            case 15: {
                R v = fma(R(-1.238056670725875e16), e, R(-5.75696351887531875e18));
                v = fma(v, e, R(-3.89554531443896569e20));
                v = fma(v, e, R(-9.11557603578717971e21));
                v = fma(v, e, R(-9.76668860977197826e22));
                v = fma(v, e, R(-5.49104937393846778e23));
                v = fma(v, e, R(-1.74715207352587611e24));
                v = fma(v, e, R(-3.28310994036181115e24));
                v = fma(v, e, R(-3.72085793241005264e24));
                v = fma(v, e, R(-2.55352995361474201e24));
                v = fma(v, e, R(-1.04829124411552567e24));
                v = fma(v, e, R(-2.49593153360839444e23));
                v = fma(v, e, R(-3.25556286992399275e22));
                v = fma(v, e, R(-2.10359446979704147e21));
                v = fma(v, e, R(-5.56506473491280812e19));
                return fma(v, e, R(-3.8379756792502125e17));
            }
            case 14: {
                R v = fma(R(4.2691609335375e14), e, R(1.733279339016225e17));
                v = fma(v, e, R(1.01396841332449162e19));
                v = fma(v, e, R(2.02793682664898325e20));
                v = fma(v, e, R(1.83238577550783129e21));
                v = fma(v, e, R(8.55113361903654604e21));
                v = fma(v, e, R(2.2155209831140142e22));
                v = fma(v, e, R(3.31110828245610914e22));
                v = fma(v, e, R(2.89721974714909549e22));
                v = fma(v, e, R(1.47701398874267613e22));
                v = fma(v, e, R(4.27556680951827302e21));
                v = fma(v, e, R(6.66322100184665925e20));
                v = fma(v, e, R(5.06984206662245812e19));
                v = fma(v, e, R(1.5599514051146025e18));
                return fma(v, e, R(1.238056670725875e16));
            }
            case 13: {
                R v = fma(R(-1.581170716125e13), e, R(-5.54990921359875e15));
                v = fma(v, e, R(-2.774954606799375e17));
                v = fma(v, e, R(-4.6804234368016125e18));
                v = fma(v, e, R(-3.51031757760120938e19));
                v = fma(v, e, R(-1.33392067948845956e20));
                v = fma(v, e, R(-2.74868503652167425e20));
                v = fma(v, e, R(-3.17155965752500875e20));
                v = fma(v, e, R(-2.06151377739125569e20));
                v = fma(v, e, R(-7.41067044160255312e19));
                v = fma(v, e, R(-1.40412703104048375e19));
                v = fma(v, e, R(-1.2764791191277125e18));
                v = fma(v, e, R(-4.624924344665625e16));
                return fma(v, e, R(-4.2691609335375e14));
            }
            case 12: {
                R v = fma(R(6.3246828645e11), e, R(1.89740485935e14));
                v = fma(v, e, R(8.0007238235925e15));
                v = fma(v, e, R(1.12010133530295e17));
                v = fma(v, e, R(6.8406188691715875e17));
                v = fma(v, e, R(2.067387036016302e18));
                v = fma(v, e, R(3.289024830025935e18));
                v = fma(v, e, R(2.81916414002223e18));
                v = fma(v, e, R(1.29211689751018875e18));
                v = fma(v, e, R(3.04027505296515e17));
                v = fma(v, e, R(3.36030400590885e16));
                v = fma(v, e, R(1.454677058835e15));
                return fma(v, e, R(1.581170716125e13));
            }
            case 11: {
                R v = fma(R(-2.749862115e10), e, R(-6.95715115095e12));
                v = fma(v, e, R(-2.4350029028325e14));
                v = fma(v, e, R(-2.77590330922905e15));
                v = fma(v, e, R(-1.34829589305411e16));
                v = fma(v, e, R(-3.14602375045959e16));
                v = fma(v, e, R(-3.71802806872497e16));
                v = fma(v, e, R(-2.24715982175685e16));
                v = fma(v, e, R(-6.74147946527055e15));
                v = fma(v, e, R(-9.2530110307635e14));
                v = fma(v, e, R(-4.870005805665e13));
                return fma(v, e, R(-6.3246828645e11));
            }
            case 10: {
                R v = fma(R(1.30945815e9), e, R(2.749862115e11));
                v = fma(v, e, R(7.83710702775e12));
                v = fma(v, e, R(7.10564370516e13));
                v = fma(v, e, R(2.664616389435e14));
                v = fma(v, e, R(4.618668408354e14));
                v = fma(v, e, R(3.848890340295e14));
                v = fma(v, e, R(1.52263793682e14));
                v = fma(v, e, R(2.664616389435e13));
                v = fma(v, e, R(1.7415793395e12));
                return fma(v, e, R(2.749862115e10));
            }
            case 9: {
                R v = fma(R(-6.891885e7), e, R(-1.178512335e10));
                v = fma(v, e, R(-2.671294626e11));
                v = fma(v, e, R(-1.8699062382e12));
                v = fma(v, e, R(-5.2090245207e12));
                v = fma(v, e, R(-6.3665855253e12));
                v = fma(v, e, R(-3.4726830138e12));
                v = fma(v, e, R(-8.013883878e11));
                v = fma(v, e, R(-6.678236565e10));
                return fma(v, e, R(-1.30945815e9));
            }
            case 8: {
                R v = fma(R(4.05405e6), e, R(5.513508e8));
                v = fma(v, e, R(9.648639e9));
                v = fma(v, e, R(5.01729228e10));
                v = fma(v, e, R(9.85539555e10));
                v = fma(v, e, R(7.88431644e10));
                v = fma(v, e, R(2.50864614e10));
                v = fma(v, e, R(2.756754e9));
                return fma(v, e, R(6.891885e7));
            }
            case 7: {
                R v = fma(R(-2.7027e5), e, R(-2.837835e7));
                v = fma(v, e, R(-3.6891855e8));
                v = fma(v, e, R(-1.35270135e9));
                v = fma(v, e, R(-1.73918745e9));
                v = fma(v, e, R(-8.1162081e8));
                v = fma(v, e, R(-1.2297285e8));
                return fma(v, e, R(-4.05405e6));
            }
            case 6: {
                R v = fma(R(2.079e4), e, R(1.62162e6));
                v = fma(v, e, R(1.486485e7));
                v = fma(v, e, R(3.567564e7));
                v = fma(v, e, R(2.675673e7));
                v = fma(v, e, R(5.94594e6));
                return fma(v, e, R(2.7027e5));
            }
            default: {
                R v = fma(R(-1.89e3), e, R(-1.0395e5));
                v = fma(v, e, R(-6.237e5));
                v = fma(v, e, R(-8.7318e5));
                v = fma(v, e, R(-3.1185e5));
                return fma(v, e, R(-2.079e4));
            }
        }
    }

    // b(theta_x, s) / vega for h = theta_x / s <= eta, t = s / 2 small enough (region I). The terms A_16 .. A_5 are
    // added from the highest one the lane needs (fewer the larger |h|), then A_4 .. A_0.
    template<Real R>
    [[nodiscard]] inline R asymptotic_scaled_normalised_black(const R& h, const R& t, const MaskOf<R>& active) noexcept {
        const R to_h = t / h;
        const R e = to_h * to_h;
        const R r = (h + t) * (h - t);
        const R h_over_r = h / r;
        const R q = h_over_r * h_over_r;

        static constexpr std::array<double, 12> k_thresholds = {
            12.347, 12.958, 13.729, 14.718, 16.016, 17.769, 20.221, 23.816, 29.419, 38.93, 57.171, 99.347,
        };
        const R key = -h - t + R(k_lbr_tau + 0.5);
        R omega = R(0.0);
        for (int idx = 0; idx < 12; ++idx) {
            const MaskOf<R> need = active & (key < R(k_thresholds[idx]));
            if (any_of(need)) {
                omega = select(need, q * (asymptotic_coefficient(16 - idx, e) + omega), omega);
            }
        }
        const R a4 = fma(fma(fma(fma(R(2.1e2), e, R(7.56e3)), e, R(2.646e4)), e, R(1.764e4)), e, R(1.89e3));
        const R a3 = fma(fma(fma(R(-30.0), e, R(-6.3e2)), e, R(-1.05e3)), e, R(-2.1e2));
        const R a2 = fma(fma(R(6.0), e, R(60.0)), e, R(30.0));
        const R a1 = fma(R(-2.0), e, R(-6.0));
        omega = fma(q, fma(q, fma(q, fma(q, a4 + omega, a3), a2), a1), R(2.0));
        return (t / r) * omega;
    }

    // -------------------------------------------------------------------------
    // Normalised Black Region II: small-t expansion (lets_be_rational.cpp lines 419-482)
    // -------------------------------------------------------------------------

    // Y'(h) = 1 + h * Y(h) avoiding subtractive cancellation, where Y(h) = Phi(h) / phi(h): a rational function of
    // 1/h^2 for h < -4, of h for -4 <= h <= -0.46875, and through erfcx above. Adapted from lets_be_rational.cpp
    // lines 419-438.
    template<Real R>
    [[nodiscard]] inline R y_prime(const R& h) noexcept {
        auto tail = [](const R& w) -> R {
            R num = fma(R(-6.6818249032616849037e4), w, R(-8.3836021460741980839e4));
            num = fma(num, w, R(-2.7805745693864308643e4));
            num = fma(num, w, R(-3.4735035445495633334e3));
            num = fma(num, w, R(-1.7556263323542206288e2));
            num = fma(num, w, R(-2.9999999999994663866));

            R den = fma(R(6.9286518679803751694e4), w, R(1.2569970380923908488e5));
            den = fma(den, w, R(6.6886794165651675684e4));
            den = fma(den, w, R(1.4562545638507033944e4));
            den = fma(den, w, R(1.4404389037604337538e3));
            den = fma(den, w, R(6.3520877744831739102e1));
            den = fma(den, w, R(1.0));
            return w * (num / den);
        };
        auto mid = [](const R& hv) -> R {
            R num = fma(R(8.4592436406580605619e-10), hv, R(4.2766597835908713583e-8));
            num = fma(-num, hv, R(3.0717392274913902347e-4));
            num = fma(-num, hv, R(5.545521007735379052e-3));
            num = fma(-num, hv, R(4.5650900351352987865e-2));
            num = fma(-num, hv, R(2.2180844736576013957e-1));
            num = fma(-num, hv, R(6.1911449879694112749e-1));
            num = fma(-num, hv, R(1.0000000000594317229));

            R den = fma(R(-3.0822020417927147113e-4), hv, R(5.5290453576936595892e-3));
            den = fma(-den, hv, R(4.6762548903194957675e-2));
            den = fma(-den, hv, R(2.3677701403094640361e-1));
            den = fma(-den, hv, R(7.6576489836589035112e-1));
            den = fma(-den, hv, R(1.5685497236077651429));
            den = fma(-den, hv, R(1.8724286369589162071));
            den = fma(-den, hv, R(1.0));
            return num / den;
        };
        const MaskOf<R> m_tail = h < R(-4.0);
        const MaskOf<R> m_mid = (!m_tail) & (h <= R(-k_cody_threshold));
        const MaskOf<R> m_small = !(m_tail | m_mid);
        R out = R(0.0);
        if (any_of(m_tail)) {
            const R ht = select(m_tail, h, R(-5.0));
            const R w = R(1.0) / (ht * ht);
            out = select(m_tail, w * (R(1.0) + tail(w)), out);
        }
        if (any_of(m_mid)) {
            out = select(m_mid, mid(select(m_mid, h, R(-1.0))), out);
        }
        if (any_of(m_small)) {
            const R hs = select(m_small, h, R(0.0));
            out = select(m_small, fma(hs * R(k_lbr_sqrt_pi_over_two), erfcx_cody(R(-k_lbr_inv_sqrt_two) * hs), R(1.0)),
                         out);
        }
        return out;
    }

    // b(theta_x, s) / vega in region II: the Taylor series in t = s / 2 to t^13. Adapted from lets_be_rational.cpp
    // lines 464-482.
    template<Real R>
    [[nodiscard]] VX_INLINE R small_t_scaled_normalised_black(const R& h, const R& t) noexcept {
        const R a = y_prime(h);
        const R h2 = h * h;
        const R t2 = t * t;

        const R b0 = R(2.0) * a;
        const R b1 = fma(a, h2 + R(3.0), R(-1.0)) * R(1.0 / 3.0);
        const R b2 = fma(a, fma(h2, h2 + R(10.0), R(15.0)), R(-7.0) - h2) * R(1.0 / 60.0);
        const R b3 =
            fma(a, fma(h2, fma(h2, h2 + R(21.0), R(105.0)), R(105.0)), fma(h2, R(-18.0) - h2, R(-57.0))) *
            R(1.0 / 2520.0);
        const R b4 = fma(a, fma(h2, fma(h2, fma(h2, h2 + R(36.0), R(378.0)), R(1260.0)), R(945.0)),
                         fma(h2, fma(h2, R(-33.0) - h2, R(-285.0)), R(-561.0))) *
                     R(1.0 / 181440.0);
        const R b5 =
            fma(a, fma(h2, fma(h2, fma(h2, fma(h2, h2 + R(55.0), R(990.0)), R(6930.0)), R(17325.0)), R(10395.0)),
                fma(h2, fma(h2, fma(h2, R(-52.0) - h2, R(-840.0)), R(-4680.0)), R(-6555.0))) *
            R(1.0 / 19958400.0);
        const R b6 =
            fma(a,
                fma(h2,
                    fma(h2, fma(h2, fma(h2, fma(h2, h2 + R(78.0), R(2145.0)), R(25740.0)), R(135135.0)), R(270270.0)),
                    R(135135.0)),
                fma(h2, fma(h2, fma(h2, fma(h2, R(-75.0) - h2, R(-1926.0)), R(-20370.0)), R(-82845.0)), R(-89055.0))) *
            R(1.0 / 3113510400.0);

        R p = fma(b6, t2, b5);
        p = fma(p, t2, b4);
        p = fma(p, t2, b3);
        p = fma(p, t2, b2);
        p = fma(p, t2, b1);
        return t * fma(p, t2, b0);
    }

    // -------------------------------------------------------------------------
    // Normalised Black Region III: optimal Cody erfc/erfcx (lets_be_rational.cpp lines 520-535)
    // -------------------------------------------------------------------------

    // b(theta_x, s) for theta_x < 0, s > 0 from the two Cody terms, each through erfc or through erfcx times its
    // Gaussian factor (whichever avoids underflow), clamped at 0.
    template<Real R>
    [[nodiscard]] VX_INLINE R normalised_black_cody(const R& theta_x, const R& s, const MaskOf<R>& active) noexcept {
        const R h = theta_x / s;
        const R t = R(0.5) * s;
        const R q1 = R(-k_lbr_inv_sqrt_two) * (h + t);
        const R q2 = R(-k_lbr_inv_sqrt_two) * (h - t);
        const MaskOf<R> c1 = q1 < R(k_cody_threshold);
        const MaskOf<R> c2 = q2 < R(k_cody_threshold);
        const MaskOf<R> m_ee = active & c1 & c2;
        const MaskOf<R> m_ex = active & c1 & (!c2);
        const MaskOf<R> m_xe = active & (!c1) & c2;
        const MaskOf<R> m_xx = active & (!c1) & (!c2);
        R two_b = R(0.0);
        if (any_of(m_ee)) {
            const R tx = select(m_ee, theta_x, R(-1.0));
            const R a1 = select(m_ee, q1, R(0.0));
            const R a2 = select(m_ee, q2, R(0.0));
            two_b = select(m_ee, fma(lbr_exp(R(0.5) * tx), erfc_cody(a1), -lbr_exp(R(-0.5) * tx) * erfc_cody(a2)),
                           two_b);
        }
        if (any_of(m_ex)) {
            const R tx = select(m_ex, theta_x, R(-1.0));
            const R hh = select(m_ex, h, R(-1.0));
            const R tt = select(m_ex, t, R(0.5));
            const R a1 = select(m_ex, q1, R(0.0));
            const R a2 = select(m_ex, q2, R(1.0));
            two_b = select(
                m_ex,
                fma(lbr_exp(R(0.5) * tx), erfc_cody(a1), -lbr_exp(R(-0.5) * fma(hh, hh, tt * tt)) * erfcx_cody(a2)),
                two_b);
        }
        if (any_of(m_xe)) {
            const R tx = select(m_xe, theta_x, R(-1.0));
            const R hh = select(m_xe, h, R(-1.0));
            const R tt = select(m_xe, t, R(0.5));
            const R a1 = select(m_xe, q1, R(1.0));
            const R a2 = select(m_xe, q2, R(0.0));
            two_b = select(
                m_xe,
                fma(lbr_exp(R(-0.5) * fma(hh, hh, tt * tt)), erfcx_cody(a1), -lbr_exp(R(-0.5) * tx) * erfc_cody(a2)),
                two_b);
        }
        if (any_of(m_xx)) {
            const R hh = select(m_xx, h, R(-1.0));
            const R tt = select(m_xx, t, R(0.5));
            const R a1 = select(m_xx, q1, R(1.0));
            const R a2 = select(m_xx, q2, R(1.0));
            two_b = select(m_xx, lbr_exp(R(-0.5) * fma(hh, hh, tt * tt)) * (erfcx_cody(a1) - erfcx_cody(a2)), two_b);
        }
        return max(R(0.0), R(0.5) * two_b);
    }

    // Normalised Black for OTM inputs (theta_x < 0, s > 0) in the lanes of `active` (0 in the others).
    // Adapted from lets_be_rational.cpp lines 597-616.
    template<Real R>
    [[nodiscard]] inline R normalised_black_otm(const R& theta_x, const R& s, const MaskOf<R>& active) noexcept {
        const MaskOf<R> m1 = active & is_region_i(theta_x, s);
        const MaskOf<R> m2 = active & (!m1) & is_region_ii(theta_x, s);
        const MaskOf<R> m3 = active & !(m1 | m2);
        R out = R(0.0);
        if (any_of(m1)) {
            const R tx = select(m1, theta_x, R(-20.0));
            const R ss = select(m1, s, R(1.0));
            out = select(m1, asymptotic_scaled_normalised_black(tx / ss, R(0.5) * ss, m1) * normalised_vega_core(tx, ss),
                         out);
        }
        if (any_of(m2)) {
            const R tx = select(m2, theta_x, R(-0.1));
            const R ss = select(m2, s, R(0.1));
            out = select(m2, small_t_scaled_normalised_black(tx / ss, R(0.5) * ss) * normalised_vega_core(tx, ss), out);
        }
        if (any_of(m3)) {
            const R tx = select(m3, theta_x, R(-1.0));
            const R ss = select(m3, s, R(1.0));
            out = select(m3, normalised_black_cody(tx, ss, m3), out);
        }
        return out;
    }

    // (b / vega, ln(vega)) for OTM inputs (theta_x < 0, s > 0) in the lanes of `active`.
    // Adapted from lets_be_rational.cpp lines 619-639.
    template<Real R>
    [[nodiscard]] inline std::tuple<R, R> scaled_normalised_black_and_ln_vega(const R& theta_x, const R& s,
                                                                              const MaskOf<R>& active) noexcept {
        const R ln_v = ln_normalised_vega_core(theta_x, s);
        const MaskOf<R> m1 = active & is_region_i(theta_x, s);
        const MaskOf<R> m2 = active & (!m1) & is_region_ii(theta_x, s);
        const MaskOf<R> m3 = active & !(m1 | m2);
        R bx = R(0.0);
        if (any_of(m1)) {
            const R tx = select(m1, theta_x, R(-20.0));
            const R ss = select(m1, s, R(1.0));
            bx = select(m1, asymptotic_scaled_normalised_black(tx / ss, R(0.5) * ss, m1), bx);
        }
        if (any_of(m2)) {
            const R tx = select(m2, theta_x, R(-0.1));
            const R ss = select(m2, s, R(0.1));
            bx = select(m2, small_t_scaled_normalised_black(tx / ss, R(0.5) * ss), bx);
        }
        if (any_of(m3)) {
            const R tx = select(m3, theta_x, R(-1.0));
            const R ss = select(m3, s, R(1.0));
            const R lnv3 = select(m3, ln_v, R(-1.0));
            bx = select(m3, normalised_black_cody(tx, ss, m3) * lbr_exp(-lnv3), bx);
        }
        return {bx, ln_v};
    }

    // -------------------------------------------------------------------------
    // Branch boundary helpers: 1 - erfcx, b_l/b_max, b_u/b_max (lets_be_rational.cpp lines 790-1012)
    // -------------------------------------------------------------------------

    // 1 - erfcx(x), by a rational function on [-0.2, 1/3] where the difference cancels. Adapted from
    // lets_be_rational.cpp lines 790-796.
    template<Real R>
    [[nodiscard]] inline R one_minus_erfcx(const R& x) noexcept {
        auto small_branch = [](const R& xv) -> R {
            R num = fma(R(1.4069285713634565e-2), xv, R(1.4069188744609651e-1));
            num = fma(num, xv, R(5.7689001208873741e-1));
            num = fma(num, xv, R(1.1514967181784756));
            num = fma(num, xv, R(1.0000000000000002));

            R den = fma(R(1.2463320728346347e-2), xv, R(1.358008134514386e-1));
            den = fma(den, xv, R(6.2486081658640257e-1));
            den = fma(den, xv, R(1.5089908593742723));
            den = fma(den, xv, R(1.9037494962421563));
            den = fma(den, xv, R(1.0));

            return xv * fma(-xv, num / den, R(1.128379167095512573896));
        };
        const MaskOf<R> m_small = (x >= R(-0.2)) & (x <= R(1.0 / 3.0));
        const MaskOf<R> m_big = !m_small;
        R out = R(0.0);
        if (any_of(m_small)) {
            out = select(m_small, small_branch(select(m_small, x, R(0.0))), out);
        }
        if (any_of(m_big)) {
            out = select(m_big, R(1.0) - erfcx_cody(select(m_big, x, R(1.0))), out);
        }
        return out;
    }

    // Degree-6 polynomial helper with explicit fma.
    template<Real R>
    [[nodiscard]] VX_INLINE R lbr_poly6(const R& x, double c0, double c1, double c2, double c3, double c4, double c5,
                                        double c6) noexcept {
        R v = fma(R(c6), x, R(c5));
        v = fma(v, x, R(c4));
        v = fma(v, x, R(c3));
        v = fma(v, x, R(c2));
        v = fma(v, x, R(c1));
        return fma(v, x, R(c0));
    }

    // Univariate b_l(x) / b_max(x) in four branches of s_c = sqrt(2 |x|), in the lanes of `active`.
    // Adapted from lets_be_rational.cpp lines 868-905.
    template<Real R>
    [[nodiscard]] inline R b_l_over_b_max(const R& s_c, const MaskOf<R>& active) noexcept {
        auto b1 = [](const R& sc) -> R {
            R num = fma(R(4.5425102093616062245e-7), sc, R(-6.4036399341479799981e-6));
            num = fma(num, sc, R(5.9716928459589189876e-3));
            num = fma(num, sc, R(3.9760631445677058375e-2));
            num = fma(num, sc, R(9.8078911786358897272e-2));
            num = fma(num, sc, R(8.0741072372882856924e-2));

            R den = fma(R(6.1254597049831720643e-2), sc, R(4.6132707108655653215e-1));
            den = fma(den, sc, R(1.3658801475711790419));
            den = fma(den, sc, R(1.8594977672287664353));
            den = fma(den, sc, R(1.0));

            const R g = num / den;
            return (sc * sc) * fma(sc, fma(sc, g, R(-0.09672719281339436290858)), R(0.07560996640296361767172));
        };
        auto b2 = [](const R& sc) -> R {
            const R num = lbr_poly6(sc, 1.9795737927598581235e-9, -2.7081288564685588037e-8, 7.5610142272549044609e-2,
                                    6.917130174466834016e-2, 2.9537058950963019803e-2, 6.5849252702302307774e-3,
                                    6.9711400639834715731e-4);
            const R den = lbr_poly6(sc, 1.0, 2.1941448525586579756, 2.1297103549995181357, 1.1571483187179784072,
                                    3.7831622253060456794e-1, 7.1714862448829349869e-2, 6.6361975827861200167e-3);
            return num / den;
        };
        auto b3 = [](const R& sc) -> R {
            const R num = lbr_poly6(sc, -9.3325115354837883291e-5, 5.3118033972794648837e-4, 7.4114855448345002595e-2,
                                    7.4039658186822817454e-2, 3.9225177407687604785e-2, 1.0022913378254090083e-2,
                                    1.7012579407246055469e-3);
            const R den = lbr_poly6(sc, 1.0, 2.2217238132228132256, 2.3441816707087403282, 1.3912323646271141826,
                                    5.3231258443501838354e-1, 1.1744005919716101572e-1, 1.6195405895930935811e-2);
            return num / den;
        };
        auto b4 = [](const R& sc) -> R {
            const R num = lbr_poly6(sc, 1.4500072297240603183e-3, -1.5116692485011195757e-3, 7.1682178310936334831e-2,
                                    3.921610857820463493e-2, 2.9342405658628443931e-2, 5.1832526171631521426e-3,
                                    1.6930208078421474854e-3);
            const R den = lbr_poly6(sc, 1.0, 1.6176313502305414664, 1.6823159175281531664, 8.4878307567372222113e-1,
                                    3.7543742137375791321e-1, 7.126137099644302999e-2, 1.6116992546788676159e-2);
            return num / den;
        };
        const MaskOf<R> m1 = active & (s_c < R(0.7099295739719539));
        const MaskOf<R> m2 = active & (s_c >= R(0.7099295739719539)) & (s_c < R(2.6267851073127395));
        const MaskOf<R> m3 = active & (s_c >= R(2.6267851073127395)) & (s_c < R(7.348469228349534));
        const MaskOf<R> m4 = active & !(m1 | m2 | m3);
        R out = R(0.0);
        if (any_of(m1)) out = select(m1, b1(select(m1, s_c, R(0.5))), out);
        if (any_of(m2)) out = select(m2, b2(select(m2, s_c, R(1.5))), out);
        if (any_of(m3)) out = select(m3, b3(select(m3, s_c, R(4.0))), out);
        if (any_of(m4)) out = select(m4, b4(select(m4, s_c, R(10.0))), out);
        return out;
    }

    // Univariate b_u(x) / b_max(x) in four branches of s_c = sqrt(2 |x|), in the lanes of `active`.
    // Adapted from lets_be_rational.cpp lines 941-978.
    template<Real R>
    [[nodiscard]] inline R b_u_over_b_max(const R& s_c, const MaskOf<R>& active) noexcept {
        auto b1 = [](const R& sc) -> R {
            R num = fma(R(4.3879556621540147458e-7), sc, R(-7.5603072110443268356e-6));
            num = fma(num, sc, R(-8.9880000946868691788e-3));
            num = fma(num, sc, R(-4.2505564862438753828e-2));
            num = fma(num, sc, R(-8.1011946637120604985e-2));
            num = fma(num, sc, R(-6.063099881233561706e-2));

            R den = fma(R(1.4703173061720980923e-1), sc, R(6.8913245453611400484e-1));
            den = fma(den, sc, R(1.5709283443886143691));
            den = fma(den, sc, R(1.8400371530721828756));
            den = fma(den, sc, R(1.0));

            const R g = num / den;
            return fma(sc * sc, fma(sc, g, R(0.0614616805805147403487)), R(0.7899085945560627246288));
        };
        auto b2 = [](const R& sc) -> R {
            const R num = lbr_poly6(sc, 7.8990944435755287611e-1, -1.2655410534988972886, -2.8803040699221003256,
                                    -2.6936198689113258727, -1.1213067281643205754, -2.1277793801691629892e-1,
                                    5.1486445905299802703e-6);
            const R den = pj_poly5(sc, 1.0, -1.6021222722060444448, -3.7242680976480704555, -3.2083117718907365085,
                                   -1.2922333835930958583, -2.3762328334050001161e-1);
            return num / den;
        };
        auto b3 = [](const R& sc) -> R {
            const R num = lbr_poly6(sc, 7.8990640048967596475e-1, 1.5993699253596663678, 1.6481729039140370242,
                                    9.8227188109869200166e-1, 3.6313557966186936883e-1, 7.8277036261179606301e-2,
                                    9.3404307364538726214e-3);
            const R den = lbr_poly6(sc, 1.0, 2.0247407005640401446, 2.0087454279103740489, 1.1627561803056961973,
                                    4.2004672123723823581e-1, 8.9130862793887234546e-2, 1.0436767768858021717e-2);
            return num / den;
        };
        auto b4 = [](const R& sc) -> R {
            const R num = lbr_poly6(sc, 7.91133825948419359e-1, 1.24653733210880042, 1.32747426980537386,
                                    6.95009705717846778e-1, 3.05965944268228457e-1, 6.02200363391352887e-2,
                                    1.29050244454344842e-2);
            const R den = lbr_poly6(sc, 1.0, 1.58117486714634672, 1.60144713247629644, 8.30040185836882436e-1,
                                    3.53071863813401531e-1, 6.95901684131758475e-2, 1.44197580643890011e-2);
            return num / den;
        };
        const MaskOf<R> m1 = active & (s_c < R(0.7745966692414833));
        const MaskOf<R> m2 = active & (s_c >= R(0.7745966692414833)) & (s_c < R(1.7888543819998317));
        const MaskOf<R> m3 = active & (s_c >= R(1.7888543819998317)) & (s_c < R(6.164414002968976));
        const MaskOf<R> m4 = active & !(m1 | m2 | m3);
        R out = R(0.0);
        if (any_of(m1)) out = select(m1, b1(select(m1, s_c, R(0.5))), out);
        if (any_of(m2)) out = select(m2, b2(select(m2, s_c, R(1.2))), out);
        if (any_of(m3)) out = select(m3, b3(select(m3, s_c, R(4.0))), out);
        if (any_of(m4)) out = select(m4, b4(select(m4, s_c, R(10.0))), out);
        return out;
    }

    // -------------------------------------------------------------------------
    // Lower and upper map functions for initial guesses (lets_be_rational.cpp lines 676-741)
    // -------------------------------------------------------------------------

    template<Real R>
    inline void compute_f_lower_map_and_derivatives(const R& x, const R& s, R& f, R& fp, R& fpp) noexcept {
        const R ax = abs(x);
        const R z = R(k_lbr_sqrt_one_over_three) * ax / s;
        const R y = z * z;
        const R s2 = s * s;
        const R phi_cdf = R(0.5) * erfc_cody(R(k_lbr_inv_sqrt_two) * z);
        const R phi_pdf = R(k_lbr_inv_sqrt_two_pi) * lbr_exp(R(-0.5) * y);
        // Factor s^2 out of bracket to cancel s^2 in the denominator, avoiding 0/0 when |x| < 1e-154.
        const R x_over_s = ax / s;
        const R bracket_over_s2 = fma(R(8.0 * k_lbr_sqrt_three), x_over_s,
                                      fma(R(3.0), s2 - R(8.0), R(-8.0) * (x_over_s * x_over_s)) * (phi_cdf / phi_pdf));
        fpp = R(k_lbr_pi_over_six) * (y / s) * phi_cdf * bracket_over_s2 * lbr_exp(fma(R(2.0), y, R(0.25) * s2));
        const R phi_cdf2 = phi_cdf * phi_cdf;
        fp = R(k_lbr_two_pi) * y * phi_cdf2 * lbr_exp(fma(R(0.125), s2, y));
        f = R(k_lbr_two_pi_over_sqrt_27) * ax * (phi_cdf2 * phi_cdf);
    }

    // Formula (4.38): separate cube roots avoid underflow when f ~ DBL_MIN and |x| > 1.
    template<Real R>
    [[nodiscard]] VX_INLINE R inverse_f_lower_map(const R& x, const R& f) noexcept {
        const R arg = R(k_lbr_sqrt_three_over_cbrt_two_pi) * cbrt(f) / cbrt(abs(x));
        return abs(x / (R(k_lbr_sqrt_three) * inverse_norm_cdf_pj(arg)));
    }

    template<Real R>
    inline void compute_f_upper_map_and_derivatives(const R& x, const R& s, R& f, R& fp, R& fpp) noexcept {
        f = R(0.5) * erfc_cody(R(0.5 * k_lbr_inv_sqrt_two) * s);
        const R r = x / s;
        const R w = r * r;
        fp = R(-0.5) * lbr_exp(R(0.5) * w);
        fpp = R(k_lbr_sqrt_pi_over_two) * lbr_exp(fma(R(0.125), s * s, w)) * w / s;
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R inverse_f_upper_map(const R& f) noexcept {
        return R(-2.0) * inverse_norm_cdf_pj(f);
    }

    // -------------------------------------------------------------------------
    // Householder iterations (lets_be_rational.cpp lines 1086-1518)
    //
    // Each runs at most k_lbr_max_iterations steps in the lanes of `active`; a lane stops when its last step was no
    // larger than k_lbr_one_step_tolerance * s, and its inputs are then replaced by harmless values so that it costs no
    // region. Householder(3) is fourth order: after a first step of relative size e0 < 1e-5 the error left is near
    // e0^4 and below the attainable accuracy (measured on 20M options: at most 3.9 units of it, against 6.9 after a
    // second step), so the second evaluation is skipped there. The reference always takes the second step.
    // The lanes of `one` (those with a tabulated guess, whose relative error is below 2.2e-5) take exactly one step,
    // of the order the branch uses (Householder(3), or (4) at the far |x| of the outer branches): from a guess within
    // 1e-4 it leaves no more error than two steps do (measured on 20M options, binned by the error of the guess).
    inline constexpr double k_lbr_one_step_tolerance = 1e-5;
    // -------------------------------------------------------------------------

    // Lowest branch: g(s) = 1/ln(b(theta_x, s)) - 1/ln(beta).
    template<Real R>
    [[nodiscard]] inline R iterate_lowest_branch(const R& beta, const R& theta_x, R s, const MaskOf<R>& active,
                                             const MaskOf<R>& one) noexcept {
        const auto [ln_beta, ln_beta_lo] = lbr_log_hi_lo(select(active, beta, R(1e-10)));
        const R inv_beta = R(1.0) / select(active, beta, R(1e-10));
        const R inv_ln_beta = R(1.0) / ln_beta;
        R ds = R(-k_lbr_dbl_max);
        MaskOf<R> live = active;
        for (int iter = 0; iter < k_lbr_max_iterations; ++iter) {
            const MaskOf<R> run = live & (abs(ds) > R(k_lbr_one_step_tolerance) * s);
            if (none_of(run)) {
                break;
            }
            const R tx = select(run, theta_x, R(-1.0));
            const R sr = select(run, s, R(0.1));
            const R br = select(run, beta, R(1e-10));
            const R lnbeta = select(run, ln_beta, R(-20.0));
            const R lnbeta_lo = select(run, ln_beta_lo, R(0.0));
            const R bx = std::get<0>(scaled_normalised_black_and_ln_vega(tx, sr, run));
            const R bpob = R(1.0) / bx;
            // The residual dln = ln(beta) - ln(b) = ln(beta / bx) + ln(2 pi) / 2 + (h^2 + t^2) / 2, compensated. Its
            // terms are tens or hundreds where dln is near 0 (ln(beta / bx) against (h^2 + t^2) / 2 in the asymptotic
            // region, or ln(beta) against ln(bx) for small t), and a rounding of any of them moves the root by a
            // fraction of an ulp of s: beta / bx with its remainder (beta - ratio bx) / beta, its logarithm as hi + lo,
            // h = theta_x / s with its remainder, h^2 and t^2 as exact products. Measured on the timing set: 0.17 ->
            // 0.01 units of attainable accuracy on average in this branch. The reference rounds ln(b) and ln(beta) (and
            // is helped there by -ffp-contract=fast fusing ln(b)). Where beta / bx is not a normal double, ln(beta) -
            // ln(bx) instead, with ln(beta) as hi + lo.
            const R h = tx / sr;
            const R isr = R(1.0) / sr; // in parallel with h; the step below needs no correctly rounded quotient
            const R h_lo = fma(-h, sr, tx) * isr;
            const R t = R(0.5) * sr;
            const R hh = h * h;
            const R tt = t * t;
            const R xs = hh + tt;
            const R xs_b = xs - hh;
            const R xs_lo =
                ((hh - (xs - xs_b)) + (tt - xs_b)) + (fma(R(2.0) * h, h_lo, fma(h, h, -hh)) + fma(t, t, -tt));
            const R ratio = br / bx; // in parallel with bpob
            const R ib = select(run, inv_beta, R(1e10));
            const MaskOf<R> ok_ratio = (ratio > R(k_lbr_dbl_min)) & (ratio < R(k_lbr_dbl_max));
            const auto [ln_r, ln_r_lo] = lbr_log_hi_lo(select(ok_ratio, ratio, bx));
            // ok_ratio: ln(beta / bx) = ln_r + ln_r_lo + rho, rho = (beta - ratio bx) / beta; otherwise ln_r + ln_r_lo
            // = ln(bx). The low parts are added last, ln_r_lo after everything else: it is the end of the log's chain.
            const R lead = select(ok_ratio, ln_r, lnbeta - ln_r);
            const R rest = fma(R(0.5), xs_lo, select(ok_ratio, fma(-ratio, bx, br) * ib, lnbeta_lo));
            const R dln =
                (fma(R(0.5), xs, lead) + R(0.5 * k_lbr_ln_two_pi)) + (select(ok_ratio, ln_r_lo, -ln_r_lo) + rest);
            const R ln_b = lnbeta - dln;
            // The Householder step is a correction of about 1e-5 s: its own roundings do not reach s, so it multiplies by
            // reciprocals (1 / s, 1 / ln(beta), bx = 1 / bpob) instead of dividing on the critical path.
            const R x2_over_s3 = hh * isr;
            const R b_h2 = fma(R(-0.25), sr, x2_over_s3);
            const R nu = ((dln * ln_b) * select(run, inv_ln_beta, R(-0.05))) * bx;
            const R lam = R(1.0) / ln_b;
            const R otl = fma(R(2.0), lam, R(1.0));
            const R h2 = fma(-bpob, otl, b_h2);
            const R c = R(3.0) * (x2_over_s3 * isr);
            const R b_h3 = fma(b_h2, b_h2, -c - R(0.25));
            const R sq_bpob = bpob * bpob;
            const R bppob = b_h2 * bpob;
            const R mu = R(6.0) * lam * (R(1.0) + lam);
            const R h3 = fma(sq_bpob, R(2.0) + mu, fma(-bppob, R(3.0) * otl, b_h3));
            R ds_new = nu * householder3_factor(nu, h2, h3);
            const MaskOf<R> m_hh4 = run & (tx < R(-190.0));
            if (any_of(m_hh4)) {
                const R b_h4 = fma(b_h2, b_h3 - R(0.5), -(b_h2 - R(2.0) * isr) * (R(2.0) * c));
                const R p_lam = fma(lam, fma(lam, fma(lam, R(24.0), R(36.0)), R(22.0)), R(6.0));
                const R h4 = fma(-bpob, fma(sq_bpob, p_lam, -bppob * fma(R(6.0), mu, R(12.0))),
                                 fma(-bppob * b_h2, R(3.0) * otl, fma(-b_h3 * bpob, R(4.0) * otl, b_h4)));
                ds_new = select(m_hh4, nu * householder4_factor(nu, h2, h3, h4), ds_new);
            }
            const MaskOf<R> m_ovf = !(abs(b_h3) < R(k_lbr_dbl_max));
            if (any_of(m_ovf)) {
                // Dimensionless scaling (nu*h2, nu^2*h3) avoids overflow in b_h2^2 and c when |x| < 1e-100.
                const R nh = (nu / sr) * h;
                const R nu_bh2 = fma(nh, h, R(-0.25) * nu * sr);
                const R nu_bpob = nu / bx;
                const R nu_h2 = fma(-nu_bpob, otl, nu_bh2);
                const R nu2_bh3 = fma(nu_bh2, nu_bh2, fma(R(-3.0) * nh, nh, R(-0.25) * nu * nu));
                const R nu2_h3 = fma(nu_bpob * nu_bpob, R(2.0) + mu, fma(R(-3.0) * nu_bh2 * nu_bpob, otl, nu2_bh3));
                const R ds_sc = nu * fma(R(0.5), nu_h2, R(1.0)) / fma(nu2_h3, R(1.0 / 6.0), R(1.0) + nu_h2);
                ds_new = select(m_ovf, ds_sc, ds_new);
            }
            s = select(run, s + ds_new, s);
            ds = select(run, ds_new, ds);
            live = run & !one;
        }
        return s;
    }

    // Highest branch (beta > b_max / 2): g(s) = ln((b_max - beta) / (b_max - b(s))).
    template<Real R>
    [[nodiscard]] inline R iterate_highest_branch(const R& beta, const R& b_max, const R& theta_x, R s,
                                                  const MaskOf<R>& active, const MaskOf<R>& one) noexcept {
        const R beta_bar = b_max - beta;
        R ds = R(-k_lbr_dbl_max);
        MaskOf<R> live = active;
        for (int iter = 0; iter < k_lbr_max_iterations; ++iter) {
            const MaskOf<R> run = live & (abs(ds) > R(k_lbr_one_step_tolerance) * s);
            if (none_of(run)) {
                break;
            }
            const R tx = select(run, theta_x, R(-1.0));
            const R sr = select(run, s, R(4.0));
            const R bb = select(run, beta_bar, R(0.05));
            const R h = tx / sr;
            const R t = R(0.5) * sr;
            const R gp = R(k_lbr_two_over_sqrt_two_pi) /
                         (erfcx_cody((t + h) * R(k_lbr_inv_sqrt_two)) + erfcx_cody((t - h) * R(k_lbr_inv_sqrt_two)));
            const R b_bar = normalised_vega_core(tx, sr) / gp;
            const R g = lbr_log(bb / b_bar);
            const R x2_over_s3 = (h * h) / sr;
            const R b_h2 = fma(R(-0.25), sr, x2_over_s3);
            const R c = R(3.0) * (x2_over_s3 / sr);
            const R b_h3 = fma(b_h2, b_h2, -c - R(0.25));
            const R nu = -g / gp;
            const R h2 = b_h2 + gp;
            const R h3 = fma(gp, fma(R(2.0), gp, R(3.0) * b_h2), b_h3);
            R ds_new = nu * householder3_factor(nu, h2, h3);
            const MaskOf<R> m_hh4 = run & (tx < R(-580.0));
            if (any_of(m_hh4)) {
                const R b_h4 = fma(b_h2, b_h3 - R(0.5), -(b_h2 - R(2.0) / sr) * (R(2.0) * c));
                const R h4 =
                    fma(gp, fma(R(6.0) * gp, fma(R(2.0), b_h2, gp), fma(R(3.0) * b_h2, b_h2, R(4.0) * b_h3)), b_h4);
                ds_new = select(m_hh4, nu * householder4_factor(nu, h2, h3, h4), ds_new);
            }
            s = select(run, s + ds_new, s);
            ds = select(run, ds_new, ds);
            live = run & !one;
        }
        return s;
    }

    // Middle branches: g(s) = b(theta_x, s) - beta.
    template<Real R>
    [[nodiscard]] inline R iterate_middle_branch(const R& beta, const R& theta_x, R s, const MaskOf<R>& active,
                                             const MaskOf<R>& one) noexcept {
        R ds = R(-k_lbr_dbl_max);
        MaskOf<R> live = active;
        for (int iter = 0; iter < k_lbr_max_iterations; ++iter) {
            const MaskOf<R> run = live & (abs(ds) > R(k_lbr_one_step_tolerance) * s);
            if (none_of(run)) {
                break;
            }
            const R tx = select(run, theta_x, R(-1.0));
            const R sr = select(run, s, R(1.0));
            const R br = select(run, beta, R(0.1));
            const R b = normalised_black_otm(tx, sr, run);
            const R inv_bp = inv_normalised_vega_core(tx, sr);
            const R nu = (br - b) * inv_bp;
            const R h = tx / sr;
            const R x2_over_s3 = (h * h) / sr;
            const R h2 = fma(R(-0.25), sr, x2_over_s3);
            const R h3 = fma(h2, h2, R(-3.0) * (x2_over_s3 / sr) - R(0.25));
            R ds_new = nu * householder3_factor(nu, h2, h3);
            const MaskOf<R> m_ovf = !(abs(h3) < R(k_lbr_dbl_max));
            if (any_of(m_ovf)) {
                // Dimensionless scaling (nu*h2, nu^2*h3) avoids overflow in h2^2 and x2_over_s3/s when |x| < 1e-100.
                const R nh = (nu / sr) * h;
                const R nu_h2 = fma(nh, h, R(-0.25) * nu * sr);
                const R nu2_h3 = fma(nu_h2, nu_h2, fma(R(-3.0) * nh, nh, R(-0.25) * nu * nu));
                const R ds_sc = nu * fma(R(0.5), nu_h2, R(1.0)) / fma(nu2_h3, R(1.0 / 6.0), R(1.0) + nu_h2);
                ds_new = select(m_ovf, ds_sc, ds_new);
            }
            s = select(run, s + ds_new, s);
            ds = select(run, ds_new, ds);
            live = run & !one;
        }
        return s;
    }

    // -------------------------------------------------------------------------
    // Initial guesses (lets_be_rational.cpp lines 1086-1518)
    // -------------------------------------------------------------------------

    // Segment 1: lowest branch (s < s_l, beta < b_l), through the lower map.
    template<Real R>
    [[nodiscard]] inline R guess_lowest(const R& beta, const R& theta_x, const R& s_l, const R& b_l) noexcept {
        R f_l, fp_l, fpp_l;
        compute_f_lower_map_and_derivatives(theta_x, s_l, f_l, fp_l, fpp_l);
        const R r_ll = convex_rc_control_param_right(R(0.0), b_l, R(0.0), f_l, R(1.0), fp_l, fpp_l, true);
        R f = rational_cubic_interpolation(beta, R(0.0), b_l, R(0.0), f_l, R(1.0), fp_l, r_ll);
        const MaskOf<R> f_pos = f > R(0.0);
        if (!all_of(f_pos)) {
            const R t = beta / b_l;
            f = select(f_pos, f, fma(f_l, t, b_l * (R(1.0) - t)) * t);
        }
        return inverse_f_lower_map(theta_x, f);
    }

    // Segment 2: lower middle (s_l <= s < s_c).
    template<Real R>
    [[nodiscard]] inline R guess_lower_middle(const R& beta, const R& theta_x, const R& s_l, const R& b_l, const R& s_c,
                                              const R& b_c, const R& b_max) noexcept {
        const R inv_v_c = R(k_lbr_sqrt_two_pi) / b_max;
        const R inv_v_l = inv_normalised_vega_core(theta_x, s_l);
        const R r_lm = convex_rc_control_param_right(b_l, b_c, s_l, s_c, inv_v_l, inv_v_c, R(0.0), false);
        return rational_cubic_interpolation(beta, b_l, b_c, s_l, s_c, inv_v_l, inv_v_c, r_lm);
    }

    // Segment 3: upper middle (s_c <= s <= s_u).
    template<Real R>
    [[nodiscard]] inline R guess_upper_middle(const R& beta, const R& theta_x, const R& s_c, const R& b_c, const R& s_u,
                                              const R& b_u, const R& b_max) noexcept {
        const R inv_v_c = R(k_lbr_sqrt_two_pi) / b_max;
        const R inv_v_u = inv_normalised_vega_core(theta_x, s_u);
        const R r_um = convex_rc_control_param_left(b_c, b_u, s_c, s_u, inv_v_c, inv_v_u, R(0.0), false);
        return rational_cubic_interpolation(beta, b_c, b_u, s_c, s_u, inv_v_c, inv_v_u, r_um);
    }

    // Segment 4: highest branch (s_u < s), through the upper map; the quadratic fallback when the rational cubic is
    // not positive or the second derivative is out of range.
    template<Real R>
    [[nodiscard]] inline R guess_highest(const R& beta, const R& theta_x, const R& s_u, const R& b_u,
                                         const R& b_max) noexcept {
        R f_u, fp_u, fpp_u;
        compute_f_upper_map_and_derivatives(theta_x, s_u, f_u, fp_u, fpp_u);
        const MaskOf<R> fpp_ok = (fpp_u > R(-k_lbr_sqrt_dbl_max)) & (fpp_u < R(k_lbr_sqrt_dbl_max));
        R f = R(-k_lbr_dbl_max);
        if (any_of(fpp_ok)) {
            const R r_uu =
                convex_rc_control_param_left(b_u, b_max, f_u, R(0.0), fp_u, R(-0.5), select(fpp_ok, fpp_u, R(0.0)), true);
            f = select(fpp_ok, rational_cubic_interpolation(beta, b_u, b_max, f_u, R(0.0), fp_u, R(-0.5), r_uu), f);
        }
        const MaskOf<R> f_bad = f <= R(0.0);
        if (any_of(f_bad)) {
            const R h = b_max - b_u;
            const R t = (beta - b_u) / h;
            const R omt = R(1.0) - t;
            f = select(f_bad, fma(f_u, omt, R(0.5) * h * t) * omt, f);
        }
        return inverse_f_upper_map(f);
    }

    // s_l = sqrt(2|x|) - sqrt(pi/2) * (1 - erfcx(sqrt(|x|))).
    // For sqrt(|x|) >= 0.02, uses two roundings (not fma) matching lets_be_rational.cpp line 1143.
    // For sqrt(|x|) < 0.02 (|x| < 4e-4), s_c and sqrt(pi/2)*ome cancel severely (and collapse to 0
    // for |x| <= 1e-32, causing NaN in guess_lowest and degraded guesses in guess_lower_middle),
    // so we evaluate the exact positive series sqrt(pi/2) * |x| * sum_{k=0}^9 (-u)^k / Gamma(k/2 + 2)
    // in u = sqrt(|x|), accurate to full double precision across (-4e-4, 0).
    template<Real R>
    [[nodiscard]] inline R compute_s_l(const R& theta_x, const R& sqrt_ax, const R& s_c, const R& ome) noexcept {
        const R sub = s_c - R(k_lbr_sqrt_pi_over_two) * ome;
        const MaskOf<R> m_tiny = sqrt_ax < R(0.02);
        if (!any_of(m_tiny)) {
            return sub;
        }
        const R u = sqrt_ax;
        R p = fma(R(-0x1.c74adf7e399edp-9), u, R(0x1.1111111111111p-7));
        p = fma(p, u, R(-0x1.390379a6c79d3p-6));
        p = fma(p, u, R(0x1.5555555555555p-5));
        p = fma(p, u, R(-0x1.6023e8dba090dp-4));
        p = fma(p, u, R(0x1.5555555555555p-3));
        p = fma(p, u, R(-0x1.341f6bc02c7ecp-2));
        p = fma(p, u, R(0x1.0000000000000p-1));
        p = fma(p, u, R(-0x1.812746b0379e7p-1));
        p = fma(p, u, R(0x1.0000000000000p+0));
        return select(m_tiny, (-theta_x) * R(k_lbr_sqrt_pi_over_two) * p, sub);
    }

    // -------------------------------------------------------------------------
    // Tabulated initial guess (tools/ref/gen_lbr_guess.py, lbr_guess_tables.hpp)
    //
    // Not in the reference. Per branch, s = G(a, u) times a closed form, with a = ln|x| and u a coordinate of beta in
    // [0, 1] on the branch; G is a polynomial of degree 5 x 5 on each of 12 x 8 cells (4 u-cells in the highest
    // branch), 96.8 KB in all. The relative error of s is below 2.2e-5 everywhere the tables serve (the generator
    // checks it against mpmath), where one Householder(3) step leaves no more than the two-step iteration does
    // (measured on 20M options: a guess within 1e-4 is enough). The tables serve 1e-14 <= |x| <= 1000, and beta >=
    // 1e-300 in the lowest branch; the other lanes keep the reference's guess and iteration. The variables are
    // computed as the generator computes them, from the same doubles:
    //   lowest        u = sqrt(2 / (2 + ln(b_l / beta))),                     s = G s_l u
    //   lower middle  u = (beta - b_l) / (beta (1 - b_l / b_c)),             s = G s_c beta / b_c
    //   upper middle  u = sqrt((beta - b_c) / (b_u - b_c)),                   s = G s_c beta / b_c
    //   highest       u = sqrt(1 / (1 + ln((b_max - b_u) / (b_max - beta)))), s = G s_u / u
    // b_max - beta is the double the highest iteration uses, so that the rounding of beta near b_max is in the
    // coordinate the fit saw and not noise.
    // -------------------------------------------------------------------------

    template<Real R>
    struct LbrTableIndex;
    template<>
    struct LbrTableIndex<double> {
        using type = int;
        VX_INLINE static int make(double v) noexcept { return static_cast<int>(v); }
        VX_INLINE static double load(const double* p, int i) noexcept { return p[i]; }
    };
    template<class Abi>
    struct LbrTableIndex<Batch<double, Abi>> {
        using type = IndexBatch<Abi>;
        VX_INLINE static IndexBatch<Abi> make(const Batch<double, Abi>& v) noexcept {
            return round_to_index(v);
        }
        VX_INLINE static Batch<double, Abi> load(const double* p, const IndexBatch<Abi>& i) noexcept {
            return gather(p, i);
        }
    };

    /// The tabulated G of one branch at a = ln|x| and coordinate u, in the lanes of `covered` (a in [a_lo, a_hi]);
    /// the other lanes read cell 0 and give a value that is discarded. The cell of a is uniform on [a_lo, a_mid)
    /// and on [a_mid, a_hi], that of u on [u0, 1]; on the cell, G = sum c[m][n] t_a^m t_u^n with t in [-1, 1].
    template<int NU, int DA, int DU, Real R>
    [[nodiscard]] VX_INLINE R lbr_table_g(const double* table, double u0, double inv_hu, const R& a, const R& u,
                                          const MaskOf<R>& covered) noexcept {
        namespace g = lbr_guess;
        const R ac = select(covered, a, R(g::a_lo));
        const R uc = select(covered, u, R(u0));
        const MaskOf<R> lo = ac < R(g::a_mid);
        const R za = select(lo, (ac - R(g::a_lo)) * R(g::inv_h0), R(double(g::na0)) + (ac - R(g::a_mid)) * R(g::inv_h1));
        // za > -1e-8 in a covered lane (a coarse logarithm at |x| = 1e-14) and za = 0 in the others, which read a_lo:
        // truncation gives the floor or 0, and only the upper edges (a = a_mid from below, a = a_hi) need a clamp.
        const R ia = min(trunc(za), select(lo, R(double(g::na0 - 1)), R(double(g::na - 1))));
        const R ta = R(2.0) * (za - ia) - R(1.0);
        const R zu = (uc - R(u0)) * R(inv_hu);
        const R iu = min(trunc(zu), R(double(NU - 1))); // u >= u0 on every branch
        const R tu = R(2.0) * (zu - iu) - R(1.0);
        using I = LbrTableIndex<R>;
        const auto base = I::make(fma(ia, R(double(NU)), iu) * R(double((DA + 1) * (DU + 1))));
        // Estrin in t_u along each row, then in t_a over the rows: 6 dependent fma instead of Horner's 10, since the
        // guess is on the critical path of the solve.
        static_assert(DA == 5 && DU == 5);
        const auto estrin5 = [](const R& t, const R& t2, const R& c0, const R& c1, const R& c2, const R& c3,
                                const R& c4, const R& c5) {
            return fma(fma(fma(c5, t, c4), t2, fma(c3, t, c2)), t2, fma(c1, t, c0));
        };
        const R tu2 = tu * tu;
        R row[DA + 1];
        for (int m = 0; m <= DA; ++m) {
            const double* c = table + m * (DU + 1);
            row[m] = estrin5(tu, tu2, I::load(c, base), I::load(c + 1, base), I::load(c + 2, base),
                             I::load(c + 3, base), I::load(c + 4, base), I::load(c + 5, base));
        }
        return estrin5(ta, ta * ta, row[0], row[1], row[2], row[3], row[4], row[5]);
    }

    /// The lanes the tables serve: 1e-14 <= |x| <= 1000, decided on |x| itself (the cell coordinate a = ln|x| is a
    /// coarse logarithm, which may fall 2e-8 outside [a_lo, a_hi] at the edges; lbr_table_g clamps it).
    template<Real R>
    [[nodiscard]] VX_INLINE MaskOf<R> lbr_table_covers(const R& abs_x) noexcept {
        return (abs_x >= R(1e-14)) & (abs_x <= R(1e3));
    }

    // The tabulated guess of each branch, in the lanes of `covered` (inputs of the branch in every lane).
    template<Real R>
    [[nodiscard]] VX_INLINE R table_guess_lowest(const R& beta, const R& a, const R& s_l, const R& b_l,
                                                 const MaskOf<R>& covered) noexcept {
        namespace g = lbr_guess;
        const R u = sqrt(R(g::lowest_kappa) / (R(g::lowest_kappa) + lbr_log_coarse(b_l / beta)));
        return lbr_table_g<g::lowest_nu, g::lowest_da, g::lowest_du>(g::lowest, g::lowest_u0, g::lowest_inv_hu, a, u,
                                                                     covered) *
               s_l * u;
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R table_guess_lower_middle(const R& beta, const R& a, const R& s_c, const R& b_l,
                                                       const R& b_c, const MaskOf<R>& covered) noexcept {
        namespace g = lbr_guess;
        const R u = (beta - b_l) / (beta * (R(1.0) - b_l / b_c));
        return lbr_table_g<g::lower_middle_nu, g::lower_middle_da, g::lower_middle_du>(
                   g::lower_middle, g::lower_middle_u0, g::lower_middle_inv_hu, a, u, covered) *
               s_c * beta / b_c;
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R table_guess_upper_middle(const R& beta, const R& a, const R& s_c, const R& b_c,
                                                       const R& b_u, const MaskOf<R>& covered) noexcept {
        namespace g = lbr_guess;
        const R u = sqrt((beta - b_c) / (b_u - b_c));
        return lbr_table_g<g::upper_middle_nu, g::upper_middle_da, g::upper_middle_du>(
                   g::upper_middle, g::upper_middle_u0, g::upper_middle_inv_hu, a, u, covered) *
               s_c * beta / b_c;
    }

    template<Real R>
    [[nodiscard]] VX_INLINE R table_guess_highest(const R& beta, const R& a, const R& s_u, const R& b_u,
                                                  const R& b_max, const MaskOf<R>& covered) noexcept {
        namespace g = lbr_guess;
        const R u =
            sqrt(R(g::highest_kappa) / (R(g::highest_kappa) + lbr_log_coarse((b_max - b_u) / (b_max - beta))));
        return lbr_table_g<g::highest_nu, g::highest_da, g::highest_du>(g::highest, g::highest_u0, g::highest_inv_hu,
                                                                        a, u, covered) *
               s_u / u;
    }

    // -------------------------------------------------------------------------
    // The solver (lets_be_rational.cpp lines 1086-1518)
    // -------------------------------------------------------------------------

    /// The way the solver takes for an input (beta, theta_x): a special case answered without iterating, or one of
    /// the four segments of the initial guess with its iteration. The values are those `lbr_classify` returns, as
    /// doubles. The reference iterates the highest segment on the middle objective when beta <= b_max / 2; that case
    /// cannot occur, since b_u / b_max >= 0.7899 for every s_c >= 0 (b_u_over_b_max is smallest at s_c = 0), so it is
    /// not kept.
    enum class LbrBranch : int {
        lowest = 0,         // beta < b_l (s < s_l): lower map, iterate_lowest_branch
        lower_middle = 1,   // b_l <= beta < b_c: iterate_middle_branch
        upper_middle = 2,   // b_c <= beta <= b_u: iterate_middle_branch
        highest = 3,        // beta > b_u: upper map, iterate_highest_branch
        special = 4,        // NaN, beta <= 0, beta >= b_max, theta_x == 0
    };
    inline constexpr int k_lbr_branches = 5;

    template<Real R>
    [[nodiscard]] VX_INLINE R branch_value(LbrBranch b) noexcept {
        return R(static_cast<double>(static_cast<int>(b)));
    }

    /// What the choice of a branch computes and the branch needs again: b_max = exp(theta_x / 2) (of the input, also
    /// in a special lane), sqrt(|theta_x|), 1 - erfcx(sqrt(|theta_x|)) and b_l (lowest and lower middle) or b_u (the
    /// others). Only b_max is meaningful in a special lane.
    template<Real R>
    struct LbrSetup {
        R b_max{}, sqrt_ax{}, ome{}, b_lu{};
    };

    // The lanes that are a special case: NaN, beta <= 0, beta >= b_max, theta_x == 0.
    template<Real R>
    [[nodiscard]] VX_INLINE MaskOf<R> lbr_is_special(const R& beta, const R& theta_x, const R& b_max) noexcept {
        return is_nan(beta) | is_nan(theta_x) | (beta <= R(0.0)) | (beta >= b_max) | (theta_x == R(0.0));
    }

    /// The branch of every lane (an LbrBranch value) for beta and theta_x <= 0, and its setup.
    template<Real R>
    [[nodiscard]] inline R lbr_classify(const R& beta, const R& theta_x, LbrSetup<R>& setup) noexcept {
        setup.b_max = lbr_exp(R(0.5) * theta_x);
        const MaskOf<R> m_live = !lbr_is_special(beta, theta_x, setup.b_max);
        R branch = branch_value<R>(LbrBranch::special);
        if (!any_of(m_live)) {
            return branch;
        }
        const R tx = select(m_live, theta_x, R(-1.0));
        const R bm = select(m_live, setup.b_max, R(0.6065306597126334));
        const R blive = select(m_live, beta, R(0.1));
        setup.sqrt_ax = sqrt(-tx);
        setup.ome = one_minus_erfcx(setup.sqrt_ax);
        const R s_c = R(k_lbr_sqrt_two) * setup.sqrt_ax;
        const R b_c = R(0.5) * bm * setup.ome;
        const MaskOf<R> m_lower = m_live & (blive < b_c);
        const MaskOf<R> m_upper = m_live & (!m_lower);
        setup.b_lu = R(0.0);
        if (any_of(m_lower)) {
            const R b_l = b_l_over_b_max(s_c, m_lower) * bm;
            setup.b_lu = select(m_lower, b_l, setup.b_lu);
            branch = select(m_lower,
                            select(blive < b_l, branch_value<R>(LbrBranch::lowest),
                                   branch_value<R>(LbrBranch::lower_middle)),
                            branch);
        }
        if (any_of(m_upper)) {
            const R b_u = b_u_over_b_max(s_c, m_upper) * bm;
            setup.b_lu = select(m_upper, b_u, setup.b_lu);
            branch = select(m_upper,
                            select(blive <= b_u, branch_value<R>(LbrBranch::upper_middle),
                                   branch_value<R>(LbrBranch::highest)),
                            branch);
        }
        return branch;
    }

    // The value of a special case in the lanes of `special` (NaN in the others).
    template<Real R>
    [[nodiscard]] inline R lbr_special_value(const R& beta, const R& theta_x, const R& b_max,
                                             const MaskOf<R>& special) noexcept {
        const MaskOf<R> m_nan = is_nan(beta) | is_nan(theta_x);
        const MaskOf<R> m_neg = (!m_nan) & (beta < R(0.0));
        const MaskOf<R> m_zero = (!m_nan) & (beta == R(0.0));
        const MaskOf<R> m_above = (!m_nan) & (!m_neg) & (!m_zero) & (beta >= b_max);
        const MaskOf<R> m_atm = special & (!m_nan) & (!m_neg) & (!m_zero) & (!m_above);
        R out = R(std::numeric_limits<double>::quiet_NaN());
        out = select(m_neg, R(k_lbr_below_intrinsic), out);
        out = select(m_zero, R(0.0), out);
        out = select(m_above, R(k_lbr_above_maximum), out);
        if (any_of(m_atm)) {
            out = select(m_atm, atm_normalised_volatility_pj(select(m_atm, beta, R(0.5))), out);
        }
        return out;
    }

    /// The initial guess in branch `Br` (not special) for lanes that all take it (`lbr_classify` gave `Br` and
    /// `setup`): the tabulated guess in the lanes the tables serve, which `covered` receives, and the reference's
    /// guess in the others.
    template<LbrBranch Br, Real R>
    [[nodiscard]] inline R lbr_guess_branch(const R& beta, const R& theta_x, const LbrSetup<R>& setup,
                                            MaskOf<R>& covered) noexcept {
        static_assert(Br != LbrBranch::special);
        // The table coordinates need about 1e-8, not the last bit: the coarse logarithm (its 2e-8 moves the guess by
        // about 1e-8, against the tables' 2.2e-5).
        const R a = lbr_log_coarse(-theta_x);
        covered = lbr_table_covers(-theta_x);
        if constexpr (Br == LbrBranch::lowest) {
            covered = covered & (beta >= R(lbr_guess::lowest_beta_min));
        }
        const MaskOf<R> fallback = !covered;
        const R s_c = R(k_lbr_sqrt_two) * setup.sqrt_ax;
        R s = R(0.0);
        if constexpr (Br == LbrBranch::lowest || Br == LbrBranch::lower_middle) {
            const R s_l = compute_s_l(theta_x, setup.sqrt_ax, s_c, setup.ome);
            if constexpr (Br == LbrBranch::lowest) {
                if (any_of(covered)) {
                    s = table_guess_lowest(beta, a, s_l, setup.b_lu, covered);
                }
                if (any_of(fallback)) {
                    s = select(fallback, guess_lowest(beta, theta_x, s_l, setup.b_lu), s);
                }
            } else {
                const R b_c = R(0.5) * setup.b_max * setup.ome;
                if (any_of(covered)) {
                    s = table_guess_lower_middle(beta, a, s_c, setup.b_lu, b_c, covered);
                }
                if (any_of(fallback)) {
                    s = select(fallback, guess_lower_middle(beta, theta_x, s_l, setup.b_lu, s_c, b_c, setup.b_max), s);
                }
            }
        } else {
            const R s_u = fma(R(k_lbr_sqrt_pi_over_two), R(2.0) - setup.ome, s_c);
            if constexpr (Br == LbrBranch::upper_middle) {
                const R b_c = R(0.5) * setup.b_max * setup.ome;
                if (any_of(covered)) {
                    s = table_guess_upper_middle(beta, a, s_c, b_c, setup.b_lu, covered);
                }
                if (any_of(fallback)) {
                    s = select(fallback, guess_upper_middle(beta, theta_x, s_c, b_c, s_u, setup.b_lu, setup.b_max), s);
                }
            } else {
                if (any_of(covered)) {
                    s = table_guess_highest(beta, a, s_u, setup.b_lu, setup.b_max, covered);
                }
                if (any_of(fallback)) {
                    s = select(fallback, guess_highest(beta, theta_x, s_u, setup.b_lu, setup.b_max), s);
                }
            }
        }
        return s;
    }

    /// The solution in branch `Br` for lanes that all take it (`lbr_classify` gave `Br` and `setup`): the guess and
    /// the iteration of lets_be_rational_otm without the choice of a branch, so the bits of lets_be_rational_otm.
    /// Where the tables serve, the tabulated guess and one Householder(3) step; elsewhere the reference's guess and
    /// up to two steps.
    template<LbrBranch Br, Real R>
    [[nodiscard]] inline R lbr_solve_branch(const R& beta, const R& theta_x, const LbrSetup<R>& setup) noexcept {
        const MaskOf<R> all = all_lanes<R>();
        if constexpr (Br == LbrBranch::special) {
            return lbr_special_value(beta, theta_x, setup.b_max, all);
        } else {
            MaskOf<R> covered = all;
            const R s = lbr_guess_branch<Br>(beta, theta_x, setup, covered);
            if constexpr (Br == LbrBranch::lowest) {
                return iterate_lowest_branch(beta, theta_x, s, all, covered);
            } else if constexpr (Br == LbrBranch::highest) {
                return iterate_highest_branch(beta, setup.b_max, theta_x, s, all, covered);
            } else {
                return iterate_middle_branch(beta, theta_x, s, all, covered);
            }
        }
    }

    // Out-of-the-money normalised implied Black volatility solver (theta_x <= 0). On a batch, the guesses are made
    // segment by segment and the iterations of a kind run once for all the lanes that need them.
    // Adapted from lets_be_rational.cpp lines 1086-1518.
    template<Real R>
    [[nodiscard]] inline R lets_be_rational_otm(const R& beta, const R& theta_x) noexcept {
        LbrSetup<R> st;
        const R branch = lbr_classify(beta, theta_x, st);
        if constexpr (std::same_as<R, double>) {
            // One branch per call: the entry point of that branch, which is what the lanes of a batch compute.
            switch (static_cast<LbrBranch>(static_cast<int>(branch))) {
                case LbrBranch::lowest: return lbr_solve_branch<LbrBranch::lowest>(beta, theta_x, st);
                case LbrBranch::lower_middle: return lbr_solve_branch<LbrBranch::lower_middle>(beta, theta_x, st);
                case LbrBranch::upper_middle: return lbr_solve_branch<LbrBranch::upper_middle>(beta, theta_x, st);
                case LbrBranch::highest: return lbr_solve_branch<LbrBranch::highest>(beta, theta_x, st);
                default: return lbr_solve_branch<LbrBranch::special>(beta, theta_x, st);
            }
        }
        const MaskOf<R> m_special = branch == branch_value<R>(LbrBranch::special);
        R out = R(0.0);
        if (any_of(m_special)) {
            out = lbr_special_value(beta, theta_x, st.b_max, m_special);
        }
        const MaskOf<R> m_live = !m_special;
        if (!any_of(m_live)) {
            return out;
        }
        const R tx = select(m_live, theta_x, R(-1.0));
        const R bm = select(m_live, st.b_max, R(0.6065306597126334));
        const R blive = select(m_live, beta, R(0.1));
        const R s_c = R(k_lbr_sqrt_two) * st.sqrt_ax;
        const R b_c = R(0.5) * bm * st.ome;
        const MaskOf<R> m_low = branch == branch_value<R>(LbrBranch::lowest);
        const MaskOf<R> m_lmid = branch == branch_value<R>(LbrBranch::lower_middle);
        const MaskOf<R> m_umid = branch == branch_value<R>(LbrBranch::upper_middle);
        const MaskOf<R> m_high = branch == branch_value<R>(LbrBranch::highest);
        const MaskOf<R> m_mid_iter = m_live & (!m_low) & (!m_high);

        R s_init = R(1.0);
        const R a = lbr_log_coarse(-tx);
        const MaskOf<R> in_range = lbr_table_covers(-tx);
        const MaskOf<R> covered = m_live & in_range & ((!m_low) | (blive >= R(lbr_guess::lowest_beta_min)));
        const MaskOf<R> fallback = m_live & !covered;
        if (any_of(m_low | m_lmid)) {
            const R s_l = compute_s_l(tx, st.sqrt_ax, s_c, st.ome);
            if (any_of(m_low & covered)) {
                const MaskOf<R> m = m_low & covered;
                const R g0 = table_guess_lowest(select(m, blive, R(0.01)), a, select(m, s_l, R(0.1)),
                                                select(m, st.b_lu, R(0.05)), m);
                s_init = select(m, g0, s_init);
            }
            if (any_of(m_low & fallback)) {
                const MaskOf<R> m = m_low & fallback;
                const R g0 = guess_lowest(select(m, blive, R(0.01)), select(m, tx, R(-1.0)), select(m, s_l, R(0.1)),
                                          select(m, st.b_lu, R(0.05)));
                s_init = select(m, g0, s_init);
            }
            if (any_of(m_lmid & covered)) {
                const MaskOf<R> m = m_lmid & covered;
                const R g1 = table_guess_lower_middle(select(m, blive, R(0.1)), a, select(m, s_c, R(1.4)),
                                                      select(m, st.b_lu, R(0.05)), select(m, b_c, R(0.17)), m);
                s_init = select(m, g1, s_init);
            }
            if (any_of(m_lmid & fallback)) {
                const MaskOf<R> m = m_lmid & fallback;
                const R g1 = guess_lower_middle(select(m, blive, R(0.1)), select(m, tx, R(-1.0)),
                                                select(m, s_l, R(0.5)), select(m, st.b_lu, R(0.05)),
                                                select(m, s_c, R(1.4)), select(m, b_c, R(0.17)), bm);
                s_init = select(m, g1, s_init);
            }
        }
        if (any_of(m_umid | m_high)) {
            const R s_u = fma(R(k_lbr_sqrt_pi_over_two), R(2.0) - st.ome, s_c);
            if (any_of(m_umid & covered)) {
                const MaskOf<R> m = m_umid & covered;
                const R g2 = table_guess_upper_middle(select(m, blive, R(0.2)), a, select(m, s_c, R(1.4)),
                                                      select(m, b_c, R(0.17)), select(m, st.b_lu, R(0.5)), m);
                s_init = select(m, g2, s_init);
            }
            if (any_of(m_umid & fallback)) {
                const MaskOf<R> m = m_umid & fallback;
                const R g2 = guess_upper_middle(select(m, blive, R(0.2)), select(m, tx, R(-1.0)),
                                                select(m, s_c, R(1.4)), select(m, b_c, R(0.17)),
                                                select(m, s_u, R(3.0)), select(m, st.b_lu, R(0.5)), bm);
                s_init = select(m, g2, s_init);
            }
            if (any_of(m_high & covered)) {
                const MaskOf<R> m = m_high & covered;
                const R g3 = table_guess_highest(select(m, blive, R(0.55)), a, select(m, s_u, R(3.0)),
                                                 select(m, st.b_lu, R(0.5)), bm, m);
                s_init = select(m, g3, s_init);
            }
            if (any_of(m_high & fallback)) {
                const MaskOf<R> m = m_high & fallback;
                const R g3 = guess_highest(select(m, blive, R(0.55)), select(m, tx, R(-1.0)), select(m, s_u, R(3.0)),
                                           select(m, st.b_lu, R(0.5)), bm);
                s_init = select(m, g3, s_init);
            }
        }

        R s_res = s_init;
        if (any_of(m_low)) {
            s_res = select(m_low, iterate_lowest_branch(blive, tx, s_init, m_low, covered), s_res);
        }
        if (any_of(m_mid_iter)) {
            s_res = select(m_mid_iter, iterate_middle_branch(blive, tx, s_init, m_mid_iter, covered), s_res);
        }
        if (any_of(m_high)) {
            s_res = select(m_high, iterate_highest_branch(blive, bm, tx, s_init, m_high, covered), s_res);
        }
        return select(m_live, s_res, out);
    }

} // namespace math::detail
VX_TARGET_END
