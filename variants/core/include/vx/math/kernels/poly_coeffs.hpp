#pragma once

/// The constants and coefficients of the math kernels that no generator writes (the others are in the headers beside
/// this one, see tools/ref/README.md): the mathematical constants, the Taylor series of `exp_` and `log_pair_` (the
/// double-double exponential and logarithm of `pow`), Wichura's AS241 (`ninv_as241_`, the seed and tail of
/// `normal_inv`), FreeBSD's tail of erfc (`erf_fdlibm_`, its notice is above it) and Cephes' sine and cosine
/// polynomials (`trig_`, for the arm of `sincos_core` beyond 2^24).
///
/// Ported from Vector (include/vector/math/detail/poly_coeffs.hpp at 6871d591), numbers unchanged. vxcore's own
/// additions: the `_tail` constants, `exp_` and `log_pair_`. Everything no kernel names has been deleted.

#include "vx/base/config.hpp"

VX_TARGET_BEGIN
namespace math::poly {

    inline constexpr double k_log2e = 1.4426950408889634073599246810019; // 1/ln2
    inline constexpr double k_ln2 = 0.6931471805599453094172321214581766;
    inline constexpr double k_inv_sqrt2 = 0.7071067811865475244008443621048490;
    inline constexpr double k_2_over_sqrtpi = 1.1283791670955125738961589031215452;
    inline constexpr double k_inv_sqrt_2pi = 0.3989422804014326779399460599343819;
    inline constexpr double k_ln2_hi = 6.93145751953125e-1;       // Cody-Waite hi
    inline constexpr double k_ln2_lo = 1.42860682030941723212e-6; // Cody-Waite lo

    // The parts of four constants that a double cannot hold: constant = k_name + k_name_tail to about 106 bits.
    inline constexpr double k_ln2_tail = 2.3190468138462996e-17;
    inline constexpr double k_inv_sqrt_2pi_tail = -2.49232720227773e-17;
    inline constexpr double k_inv_sqrt2_tail = -0x1.bdd3413b26456p-55; // 1/sqrt(2) - k_inv_sqrt2

    /// exp: e^r = 1 + r + r^2 (C2 + C3 r + ... + C13 r^11), the Taylor coefficients 1/k!. Each quotient is the
    /// correctly rounded one (both operands are exact).
    namespace exp_ {
        inline constexpr double C2 = 1.0 / 2.0;
        inline constexpr double C3 = 1.0 / 6.0;
        inline constexpr double C4 = 1.0 / 24.0;
        inline constexpr double C5 = 1.0 / 120.0;
        inline constexpr double C6 = 1.0 / 720.0;
        inline constexpr double C7 = 1.0 / 5040.0;
        inline constexpr double C8 = 1.0 / 40320.0;
        inline constexpr double C9 = 1.0 / 362880.0;
        inline constexpr double C10 = 1.0 / 3628800.0;
        inline constexpr double C11 = 1.0 / 39916800.0;
        inline constexpr double C12 = 1.0 / 479001600.0;
        inline constexpr double C13 = 1.0 / 6227020800.0;
    } // namespace exp_

    /// log as a pair (`log_pair`): log(m) = 2 atanh(s) = 2s + s z (2/3 + z R(z)), z = s^2, |s| <= 0.1716. 2/3 and 2/5
    /// are held to 106 bits; R is the Taylor series 2/5 + 2z/7 + ... + 2z^10/25 (truncation below 2^-66 relative).
    namespace log_pair_ {
        inline constexpr double TWO_THIRDS = 0x1.5555555555555p-1;
        inline constexpr double TWO_THIRDS_LO = 0x1.5555555555555p-55;
        inline constexpr double R0 = 2.0 / 5.0;
        inline constexpr double R0_LO = -2.2204460492503132e-17; // 2/5 - R0
        inline constexpr double R1 = 2.0 / 7.0;
        inline constexpr double R2 = 2.0 / 9.0;
        inline constexpr double R3 = 2.0 / 11.0;
        inline constexpr double R4 = 2.0 / 13.0;
        inline constexpr double R5 = 2.0 / 15.0;
        inline constexpr double R6 = 2.0 / 17.0;
        inline constexpr double R7 = 2.0 / 19.0;
        inline constexpr double R8 = 2.0 / 21.0;
        inline constexpr double R9 = 2.0 / 23.0;
        inline constexpr double R10 = 2.0 / 25.0;
    } // namespace log_pair_

    /// log_pair (pow): the edge of the reduction interval. The logarithms have their own constants (log_coeffs.hpp).
    namespace log_ {
        inline constexpr double SQRTHF = 0.70710678118654752440;
    }

    // normal_inv: Wichura AS241 (PPND16) on q = p - 0.5, explicit-fma Horner shared by all tiers:
    //   |q| <= 0.425: r = 0.180625 - q*q, z = q * A(r)/B(r);  otherwise r = sqrt(-log(min(p, 1-p))) and
    //   z = sign(q) * C(r - 1.6)/D(r - 1.6) for r <= 5, sign(q) * E(r - 5.0)/F(r - 5.0) for r > 5
    namespace ninv_as241_ {
        // Central branch, |q| <= 0.425, argument r = 0.180625 - q*q.
        inline constexpr double A0 = 3.3871328727963666080e0;
        inline constexpr double A1 = 1.3314166789178437745e+2;
        inline constexpr double A2 = 1.9715909503065514427e+3;
        inline constexpr double A3 = 1.3731693765509461125e+4;
        inline constexpr double A4 = 4.5921953931549871457e+4;
        inline constexpr double A5 = 6.7265770927008700853e+4;
        inline constexpr double A6 = 3.3430575583588128105e+4;
        inline constexpr double A7 = 2.5090809287301226727e+3;
        inline constexpr double B1 = 4.2313330701600911252e+1;
        inline constexpr double B2 = 6.8718700749205790830e+2;
        inline constexpr double B3 = 5.3941960214247511077e+3;
        inline constexpr double B4 = 2.1213794301586595867e+4;
        inline constexpr double B5 = 3.9307895800092710610e+4;
        inline constexpr double B6 = 2.8729085735721942674e+4;
        inline constexpr double B7 = 5.2264952788528545610e+3;
        // Tail branch, r0 = sqrt(-log(up)) <= 5, argument r0 - 1.6.
        inline constexpr double C0 = 1.42343711074968357734e0;
        inline constexpr double C1 = 4.63033784615654529590e0;
        inline constexpr double C2 = 5.76949722146069140550e0;
        inline constexpr double C3 = 3.64784832476320460504e0;
        inline constexpr double C4 = 1.27045825245236838258e0;
        inline constexpr double C5 = 2.41780725177450611770e-1;
        inline constexpr double C6 = 2.27238449892691845833e-2;
        inline constexpr double C7 = 7.74545014278341407640e-4;
        inline constexpr double D1 = 2.05319162663775882187e0;
        inline constexpr double D2 = 1.67638483018380384940e0;
        inline constexpr double D3 = 6.89767334985100004550e-1;
        inline constexpr double D4 = 1.48103976427480074590e-1;
        inline constexpr double D5 = 1.51986665636164571966e-2;
        inline constexpr double D6 = 5.47593808499534494600e-4;
        inline constexpr double D7 = 1.05075007164441684324e-9;
        // Tail branch, r0 > 5, argument r0 - 5.0.
        inline constexpr double E0 = 6.65790464350110377720e0;
        inline constexpr double E1 = 5.46378491116411436990e0;
        inline constexpr double E2 = 1.78482653991729133580e0;
        inline constexpr double E3 = 2.96560571828504891230e-1;
        inline constexpr double E4 = 2.65321895265761230930e-2;
        inline constexpr double E5 = 1.24266094738807843860e-3;
        inline constexpr double E6 = 2.71155556874348757815e-5;
        inline constexpr double E7 = 2.01033439929228813265e-7;
        inline constexpr double F1 = 5.99832206555887937690e-1;
        inline constexpr double F2 = 1.36929880922735805310e-1;
        inline constexpr double F3 = 1.48753612908506148525e-2;
        inline constexpr double F4 = 7.86869131145613259100e-4;
        inline constexpr double F5 = 1.84631831751005468180e-5;
        inline constexpr double F6 = 1.42151175831644588870e-7;
        inline constexpr double F7 = 2.04426310338993978564e-15;
        /// The branch boundary, in `q = p - 0.5`. AS241's own split.
        inline constexpr double central_max_q = 0.425;
        /// The inner tail rational's boundary, in `r0 = sqrt(-log(up))`.
        inline constexpr double tail_split_r = 5.0;
    } // namespace ninv_as241_

    /// The far tail of erfc (`erfc_tail`, and through it `erfc_core` above 6 and `normal_cdf_core` below -8): the
    /// rational approximations of FreeBSD's lib/msun/src/s_erf.c (Sun's fdlibm), lines 150-190, numbers unchanged. The
    /// rest of that file (the central and near arms) is no longer used: erf, erfc and normal_cdf run on the tables of
    /// gauss_tables.hpp. What is built around the tail (the exact argument, the exponent as a pair, the compensated
    /// sums) is vxcore's: see `erfc_tail` and `normal_cdf_tail` in cores.hpp. The notice that goes with them, from the
    /// head of that file:
    ///
    ///   ====================================================
    ///   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    ///
    ///   Developed at SunPro, a Sun Microsystems, Inc. business.
    ///   Permission to use, copy, modify, and distribute this
    ///   software is freely granted, provided that this notice
    ///   is preserved.
    ///   ====================================================
    ///
    /// The comment after each coefficient is its name in the source, and each array lists a polynomial's coefficients
    /// as `horner` takes them, the highest degree first. The approximation:
    ///
    ///   1.25 <= x               erfc(x) = e^(-x^2 - 0.5625 + R / S) / x, w = 1/x^2, R = ra0 + ra1 w + ... + ra7 w^7,
    ///                           S = 1 + sa1 w + ... + sa8 w^8 for x < 1/0.35 (`tail_split`), and
    ///                           R = rb0 + ... + rb6 w^6, S = 1 + sb1 w + ... + sb7 w^7 above
    namespace erf_fdlibm_ {
        /// Where the tail switches from (ra, sa) to (rb, sb): 1/0.35.
        inline constexpr double tail_split = 2.857142857142857;
        inline constexpr double ra[8] = {
            -9.81432934416914548592e+00, // ra7
            -8.12874355063065934246e+01, // ra6
            -1.84605092906711035994e+02, // ra5
            -1.62396669462573470355e+02, // ra4
            -6.23753324503260060396e+01, // ra3
            -1.05586262253232909814e+01, // ra2
            -6.93858572707181764372e-01, // ra1
            -9.86494403484714822705e-03, // ra0
        };
        inline constexpr double sa[8] = {
            -6.04244152148580987438e-02, // sa8
            6.57024977031928170135e+00,  // sa7
            1.08635005541779435134e+02,  // sa6
            4.29008140027567833386e+02,  // sa5
            6.45387271733267880336e+02,  // sa4
            4.34565877475229228821e+02,  // sa3
            1.37657754143519042600e+02,  // sa2
            1.96512716674392571292e+01,  // sa1
        };
        inline constexpr double rb[7] = {
            -4.83519191608651397019e+02, // rb6
            -1.02509513161107724954e+03, // rb5
            -6.37566443368389627722e+02, // rb4
            -1.60636384855821916062e+02, // rb3
            -1.77579549177547519889e+01, // rb2
            -7.99283237680523006574e-01, // rb1
            -9.86494292470009928597e-03, // rb0
        };
        inline constexpr double sb[7] = {
            -2.24409524465858183362e+01, // sb7
            4.74528541206955367215e+02,  // sb6
            2.55305040643316442583e+03,  // sb5
            3.19985821950859553908e+03,  // sb4
            1.53672958608443695994e+03,  // sb3
            3.25792512996573918826e+02,  // sb2
            3.03380607434824582924e+01,  // sb1
        };
    } // namespace erf_fdlibm_

    // sin/cos of `sincos_core` (the arm for |x| >= 2^24; the fast arm has its own, trig_fast_coeffs.hpp): Cephes on
    // r in [-pi/4, pi/4], sin(r) = r + r*z*S(z), cos(r) = 1 - z/2 + z*z*C(z), z = r*r, on the remainder of
    // `trig_reduce`.
    namespace trig_ {
        inline constexpr double S0 = 1.58962301576546568060E-10;
        inline constexpr double S1 = -2.50507477628578072866E-8;
        inline constexpr double S2 = 2.75573136213857245213E-6;
        inline constexpr double S3 = -1.98412698295895385996E-4;
        inline constexpr double S4 = 8.33333333332211858878E-3;
        inline constexpr double S5 = -1.66666666666666307295E-1;
        inline constexpr double C0 = -1.13585365213876817300E-11;
        inline constexpr double C1 = 2.08757008419747316778E-9;
        inline constexpr double C2 = -2.75573141792967388112E-7;
        inline constexpr double C3 = 2.48015872888517045348E-5;
        inline constexpr double C4 = -1.38888888888730564116E-3;
        inline constexpr double C5 = 4.16666666666665929218E-2;
    } // namespace trig_

} // namespace math::poly
VX_TARGET_END
