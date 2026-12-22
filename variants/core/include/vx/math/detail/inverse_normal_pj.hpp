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

/// Inverse cumulative normal distribution and erfinv, adapted from normaldistribution.cpp
/// (lines 178-266) of Peter Jaeckel's "Let's Be Rational" revision 1520.
///
/// Every Horner step uses explicit vx::fma because vxcore compiles with -ffp-contract=off.
/// `detail::lbr_log` (Tang N = 128 table, 0.997 ULP; see lbr_accurate.hpp) is used in the
/// tail branch `r = sqrt(-log(p))`; since `dr/dp = -1/(2 r p)` and `r >= 1.3568`, its error
/// enters `r` attenuated by `1 / (2 r^2)`. Measured max error of `inverse_norm_cdf_pj` against
/// 80-bit long-double Newton refinement is 5 integer ULP (near 1 - p = 7.4e-15).

#include "vx/math.hpp"
#include "vx/math/detail/lbr_accurate.hpp"
#include "vx/simd/real.hpp"

VX_TARGET_BEGIN
namespace math::detail {

    // ======================================================================================
    // Copyright © 2024 Peter Jäckel.
    //
    // Permission to use, copy, modify, and distribute this software is freely granted,
    // provided that this notice is preserved.
    //
    // WARRANTY DISCLAIMER
    // The Software is provided "as is" without warranty of any kind, either express or implied,
    // including without limitation any implied warranties of condition, uninterrupted use,
    // merchantability, fitness for a particular purpose, or non-infringement.
    // ======================================================================================
    //
    // Algorithm: "PJ-2024-Inverse-Normal" (normaldistribution.cpp lines 194-266).

    inline constexpr double k_pj_u_max = 0.3413447460685429; // Phi(1) - 1/2
    inline constexpr double k_pj_inv_sqrt_two = 0.70710678118654752440084436210484903928483593768847;
    inline constexpr double k_pj_sqrt_two_pi_hi = 0x1.40d931ff62706p+1; // sqrt(2 pi) = hi + lo
    inline constexpr double k_pj_sqrt_two_pi_lo = -0x1.a6a0d6f814637p-53;
    inline constexpr double k_pj_pi_over_12 = 0x1.0c152382d7366p-2;

    // Evaluates a degree-5 polynomial c0 + r*(c1 + r*(c2 + r*(c3 + r*(c4 + r*c5)))) with explicit fma.
    template<Real R>
    [[nodiscard]] VX_INLINE R pj_poly5(const R& r, double c0, double c1, double c2, double c3, double c4,
                                       double c5) noexcept {
        R v = fma(R(c5), r, R(c4));
        v = fma(v, r, R(c3));
        v = fma(v, r, R(c2));
        v = fma(v, r, R(c1));
        return fma(v, r, R(c0));
    }

    // Branch I of PJ-2024-Inverse-Normal: r in [1.35684, 2.05), |x| in [1, 2.1712).
    // Adapted from normaldistribution.cpp line 218.
    template<Real R>
    [[nodiscard]] VX_INLINE R pj_low_branch_1(const R& r) noexcept {
        const R num = pj_poly5(r, 3.691562302945566191, 4.7170590600740689449e1, 6.5451292110261454609e1,
                               -7.4594687726045926821e1, -8.3383894003636969722e1, -1.3054072340494093704e1);
        const R den = pj_poly5(r, 1.0, 2.0837211328697753726e1, 7.1813812182579255459e1, 5.9270122556046077717e1,
                               9.2216887978737432303, 1.8295174852053530579e-4);
        return num / den;
    }

    // Branch II of PJ-2024-Inverse-Normal: r in [2.05, 3.41), |x| in [2.1712, 4.2905).
    // Adapted from normaldistribution.cpp line 220.
    template<Real R>
    [[nodiscard]] VX_INLINE R pj_low_branch_2(const R& r) noexcept {
        const R num = pj_poly5(r, 3.2340179116317970288, 1.449177828689122096e1, 6.8397370256591532878e-1,
                               -1.81254427791789183e1, -1.005916339568646151e1, -1.2013147879435525574);
        const R den = pj_poly5(r, 1.0, 8.8820931773304337525, 1.4656370665176799712e1, 7.1369811056109768745,
                               8.4884892199149255469e-1, 1.0957576098829595323e-5);
        return num / den;
    }

    // Branch III of PJ-2024-Inverse-Normal: r in [3.41, 6.7), |x| in [4.2905, 9.1375).
    // Adapted from normaldistribution.cpp line 222.
    template<Real R>
    [[nodiscard]] VX_INLINE R pj_low_branch_3(const R& r) noexcept {
        const R num = pj_poly5(r, 3.1252235780087584807, 9.9483724317036560676, -5.1633929115525534628,
                               -1.1070534689309368061e1, -2.8699061335882526744, -1.5414319494013597492e-1);
        const R den = pj_poly5(r, 1.0, 7.076769154309171622, 8.1086341122361532407, 2.0307076064309043613,
                               1.0897972234131828901e-1, 1.3565983564441297634e-7);
        return num / den;
    }

    // Branch IV of PJ-2024-Inverse-Normal: r in [6.7, 12.9), |x| in [9.1375, 18.0331).
    // Adapted from normaldistribution.cpp line 225.
    template<Real R>
    [[nodiscard]] VX_INLINE R pj_low_branch_4(const R& r) noexcept {
        const R num = pj_poly5(r, 2.6161264950897283681, 2.250881388987032271, -3.688196041019692267,
                               -2.9644251353150605663, -4.7595169546783216436e-1, -1.612303318390145052e-2);
        const R den = pj_poly5(r, 1.0, 3.2517455169035921495, 2.1282030272153188194, 3.3663746405626400164e-1,
                               1.1400087282177594359e-2, 3.0848093570966787291e-9);
        return num / den;
    }

    // Branch V of PJ-2024-Inverse-Normal: r >= 12.9, |x| >= 18.0331 (down to subnormal p).
    // Adapted from normaldistribution.cpp line 227.
    template<Real R>
    [[nodiscard]] VX_INLINE R pj_low_branch_5(const R& r) noexcept {
        const R num = pj_poly5(r, 2.3226849047872302955, -4.2799650734502094297e-2, -2.5894451568465728432,
                               -8.6385181219213758847e-1, -6.5127593753781672404e-2, -1.0566357727202585402e-3);
        const R den = pj_poly5(r, 1.0, 1.9361316119254412206, 6.1320841329197493341e-1, 4.6054974512474443189e-2,
                               7.471447992167225483e-4, 2.3135343206304887818e-11);
        return num / den;
    }

    // Specialisation of Phi^{-1}(p) for x <= -1, i.e., p <= 0.15865525393145705.
    // NaN passes through and yields NaN.
    // Adapted from normaldistribution.cpp lines 205-228.
    template<Real R>
    [[nodiscard]] inline R inverse_norm_cdf_for_low_probabilities(const R& p) noexcept {
        const R r = sqrt(-lbr_log(p));
        if constexpr (std::same_as<R, double>) {
            if (r < 2.05) {
                return pj_low_branch_1(r);
            }
            if (r < 3.41) {
                return pj_low_branch_2(r);
            }
            if (r < 6.7) {
                return pj_low_branch_3(r);
            }
            if (r < 12.9) {
                return pj_low_branch_4(r);
            }
            return pj_low_branch_5(r);
        }
        const MaskOf<R> m1 = r < R(2.05);
        const MaskOf<R> m2 = (r >= R(2.05)) & (r < R(3.41));
        const MaskOf<R> m3 = (r >= R(3.41)) & (r < R(6.7));
        const MaskOf<R> m4 = (r >= R(6.7)) & (r < R(12.9));
        const MaskOf<R> m5 = !(m1 | m2 | m3 | m4); // includes NaN
        R out = R(0.0);
        if (any_of(m1)) {
            out = select(m1, pj_low_branch_1(select(m1, r, R(1.5))), out);
        }
        if (any_of(m2)) {
            out = select(m2, pj_low_branch_2(select(m2, r, R(2.5))), out);
        }
        if (any_of(m3)) {
            out = select(m3, pj_low_branch_3(select(m3, r, R(4.5))), out);
        }
        if (any_of(m4)) {
            out = select(m4, pj_low_branch_4(select(m4, r, R(9.0))), out);
        }
        if (any_of(m5)) {
            out = select(m5, pj_low_branch_5(select(m5, r, R(15.0))), out);
        }
        return out;
    }

    // Inverse of Phi(x) - 1/2 for u in [-u_max, u_max] (i.e., x in [-1, 1]).
    // Adapted from normaldistribution.cpp lines 236-247.
    template<Real R>
    [[nodiscard]] inline R inverse_norm_cdf_minus_half_midrange(const R& u) noexcept {
        const R s = fma(-u, u, R(k_pj_u_max * k_pj_u_max));
        R num = fma(R(-7.58939881401259242), s, R(1.34233243502653864e2));
        num = fma(num, s, R(6.90489242061408612e2));
        num = fma(num, s, R(7.4997781456657924e2));
        num = fma(num, s, R(3.01870541922933937e2));
        num = fma(num, s, R(5.0260572167303103e1));
        num = fma(num, s, R(2.92958954698308805));

        const R den = pj_poly5(s, 1.0, 1.8918538074574598e1, 1.29404120448755281e2, 3.86821208540417453e2,
                               4.79123914509756757e2, 1.79227008508102628e2);
        return u * (num / den);
    }

    // Inverse standard normal CDF Phi^{-1}(p) for p in (0, 1).
    // Adapted from normaldistribution.cpp lines 250-256.
    template<Real R>
    [[nodiscard]] inline R inverse_norm_cdf_pj(const R& p) noexcept {
        const R u = p - R(0.5);
        if constexpr (std::same_as<R, double>) {
            if (abs(u) < k_pj_u_max) {
                return inverse_norm_cdf_minus_half_midrange(u);
            }
            return u > 0.0 ? -inverse_norm_cdf_for_low_probabilities(1.0 - p)
                           : inverse_norm_cdf_for_low_probabilities(p);
        }
        const MaskOf<R> m_mid = abs(u) < R(k_pj_u_max);
        const MaskOf<R> m_tail = !m_mid; // includes NaN
        R out = R(0.0);
        if (any_of(m_mid)) {
            out = select(m_mid, inverse_norm_cdf_minus_half_midrange(select(m_mid, u, R(0.0))), out);
        }
        if (any_of(m_tail)) {
            const MaskOf<R> m_hi = u > R(0.0);
            const R pt = select(m_hi, R(1.0) - p, p);
            const R tail = inverse_norm_cdf_for_low_probabilities(select(m_tail, pt, R(0.1)));
            out = select(m_tail, select(m_hi, -tail, tail), out);
        }
        return out;
    }

    // Inverse error function erfinv(e) avoiding subtractive cancellation near e = 0.
    // Adapted from normaldistribution.cpp lines 259-266.
    template<Real R>
    [[nodiscard]] inline R erfinv_pj(const R& e) noexcept {
        const MaskOf<R> m_mid = abs(e) < R(2.0 * k_pj_u_max);
        const MaskOf<R> m_tail = !m_mid; // includes NaN
        R out = R(0.0);
        if (any_of(m_mid)) {
            out = select(m_mid,
                         inverse_norm_cdf_minus_half_midrange(select(m_mid, R(0.5) * e, R(0.0))) * R(k_pj_inv_sqrt_two),
                         out);
        }
        if (any_of(m_tail)) {
            const MaskOf<R> m_neg = e < R(0.0);
            const R pt = select(m_neg, fma(R(0.5), e, R(0.5)), fma(R(-0.5), e, R(0.5)));
            const R tail = inverse_norm_cdf_for_low_probabilities(select(m_tail, pt, R(0.1)));
            out = select(m_tail, select(m_neg, tail, -tail) * R(k_pj_inv_sqrt_two), out);
        }
        return out;
    }

    // The implied normalised volatility at the money, s = 2 sqrt(2) erfinv(beta) for 0 <= beta < 1, as
    // 2 Phi^{-1}(1/2 + beta / 2) through the branches of inverse_norm_cdf_pj: the factor 2 is exact, where the
    // reference's sqrt(8) times erfinv's 1 / sqrt(2) rounds twice and leaves a bias (+0.7 ulp of s here, -0.35 in the
    // reference, measured against long double on s in [1e-6, 2]).
    template<Real R>
    [[nodiscard]] inline R atm_normalised_volatility_pj(const R& beta) noexcept {
        const MaskOf<R> m_tiny = beta < R(0x1p-20);
        const MaskOf<R> m_mid = (!m_tiny) & (beta < R(2.0 * k_pj_u_max));
        const MaskOf<R> m_tail = !(m_tiny | m_mid); // includes NaN
        R out = R(0.0);
        if (any_of(m_tiny)) {
            // s = sqrt(2 pi) beta (1 + pi beta^2 / 12 + O(beta^4)), the next term about 1e-25 relative, with sqrt(2 pi)
            // in two doubles: the rational of the middle branch has a fixed error of a few 1e-17 at beta -> 0.
            const R b = select(m_tiny, beta, R(0.0));
            const R corr = b * fma(R(k_pj_pi_over_12 * k_pj_sqrt_two_pi_hi), b * b, R(k_pj_sqrt_two_pi_lo));
            out = select(m_tiny, fma(b, R(k_pj_sqrt_two_pi_hi), corr), out);
        }
        if (any_of(m_mid)) {
            out =
                select(m_mid, R(2.0) * inverse_norm_cdf_minus_half_midrange(select(m_mid, R(0.5) * beta, R(0.1))), out);
        }
        if (any_of(m_tail)) {
            const R pt = fma(R(-0.5), select(m_tail, beta, R(0.9)), R(0.5));
            out = select(m_tail, R(-2.0) * inverse_norm_cdf_for_low_probabilities(pt), out);
        }
        return out;
    }

} // namespace math::detail
VX_TARGET_END
