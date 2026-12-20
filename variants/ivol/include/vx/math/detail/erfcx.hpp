#pragma once

/// Cody's rational Chebyshev approximations for erf, erfc, and erfcx(x) = exp(x^2) * erfc(x).
///
/// Written afresh from the published algorithm and Table I-III coefficients in:
///   W. J. Cody, "Rational Chebyshev approximations for the error function",
///   Mathematics of Computation, Vol. 23, No. 107 (July 1969), pp. 631-637.
///
/// The domain is split at 0.46875 (15/32) and 4.0:
///   |x| <= 0.46875:         erf(x) = x * P_a(x^2) / Q_b(x^2), erfc(x) = 1 - erf(x)
///   0.46875 < |x| <= 4.0:   erfcx(|x|) = P_c(|x|) / Q_d(|x|)
///   |x| > 4.0:              erfcx(|x|) = (1/sqrt(pi) - ysq * P_p(ysq) / Q_q(ysq)) / |x|, ysq = 1 / x^2
/// Above 0.46875 and below 32, Tables II and III are replaced by a piecewise polynomial without division
/// (`erfcx_pieces`, 16 pieces per binade of degree 8, 1.03 eps; not Cody's); Table III serves above 32.
///
/// Every Horner step uses explicit vx::fma because vxcore compiles with -ffp-contract=off.
///
/// Accuracy: uses `detail::lbr_exp` (0.506 ULP normal, 0.743 ULP subnormal; see lbr_accurate.hpp) instead of `math::exp`.
/// Measured max integer ULP against 80-bit long double (test_black.cpp):
///   - `erfcx_cody`: 2 ULP on [-26, 0), 3 ULP on [0, 4], 4 ULP on (4, 1e4]
///   - `erfc_cody`:  3 ULP on [-26, 26.5]
///   - `erf_cody`:   3 ULP on [-6, 6]
/// exp(+-x^2) takes the rounding error of x^2 exactly (fma) as a first-order correction, so `lbr_exp`'s error is
/// multiplied by 1 rather than x^2 (Cody splits x on a 1/16 grid and takes two exponentials instead).
///
/// Note: in this file, `erfcx_cody(x)` overflows to +inf for x < -26.609 (where 2 * exp(x^2) > DBL_MAX)
/// and for x == -inf; `erfc_cody(x)` underflows to 0 for x > 27.3 and saturates to 2 for x < -27.3.
/// NaN inputs propagate NaN.

#include "vx/math.hpp"
#include "vx/math/detail/erfcx_tables.hpp"
#include "vx/math/detail/lbr_accurate.hpp"
#include "vx/simd/real.hpp"

#include <bit>
#include <cstdint>

VX_TARGET_BEGIN
namespace math::detail {

    inline constexpr double k_cody_threshold = 0.46875; // 15 / 32
    inline constexpr double k_cody_four = 4.0;
    inline constexpr double k_inv_sqrt_pi = 0.564189583547756286948079451560772585844;
    // erfc(27.23) < DBL_TRUE_MIN / 2; capping at 27.3 avoids overflow in y*y for huge |x|.
    inline constexpr double k_cody_erfc_cutoff = 27.3;

    // Cody (1969), Table I: erf(x) / x for |x| <= 0.46875 (degree (4,4) in z = x^2).
    template<Real R>
    [[nodiscard]] VX_INLINE R cody_erf_small(const R& x) noexcept {
        const R z = x * x;
        R num = fma(R(0.185777706184603153), z, R(3.16112374387056560));
        num = fma(num, z, R(113.864154151050156));
        num = fma(num, z, R(377.485237685302021));
        num = fma(num, z, R(3209.37758913846947));

        R den = z + R(23.6012909523441209);
        den = fma(den, z, R(244.024637934444173));
        den = fma(den, z, R(1282.61652607737228));
        den = fma(den, z, R(2844.23683343917062));

        return x * (num / den);
    }

    // Cody (1969), Table III: erfcx(y) for y > 4.0 (degree (5,5) in z = 1 / y^2).
    template<Real R>
    [[nodiscard]] VX_INLINE R cody_erfcx_large(const R& y) noexcept {
        const R z = R(1.0) / (y * y);
        R num = fma(R(0.0163153871373020978), z, R(0.305326634961232344));
        num = fma(num, z, R(0.360344899949804439));
        num = fma(num, z, R(0.125781726111229246));
        num = fma(num, z, R(0.0160837851487422766));
        num = fma(num, z, R(6.58749161529837803e-4));

        R den = z + R(2.56852019228982242);
        den = fma(den, z, R(1.87295284992346047));
        den = fma(den, z, R(0.527905102951428412));
        den = fma(den, z, R(0.0605183413124413191));
        den = fma(den, z, R(0.00233520497626869185));

        return fma(-z, num / den, R(k_inv_sqrt_pi)) / y;
    }

    // exp(-y^2) for y >= 0 (y <= 27.3): y^2 = p + e exactly (p = y * y rounded, e = fma(y, y, -p)), and
    // exp(-y^2) = exp(-p) (1 - e) to within e^2 / 2 < 1e-26: one exponential and an fma. Cody splits y on a 1/16
    // grid and takes two exponentials instead.
    template<Real R>
    [[nodiscard]] VX_INLINE R cody_exp_neg_sq(const R& y) noexcept {
        const R p = y * y;
        const R e = fma(y, y, -p);
        const R r = lbr_exp(-p);
        return fma(-r, e, r);
    }

    // exp(+y^2) for y >= 0 (finite below 26.64), the same way: exp(p) (1 + e); +inf where exp(p) overflows (the
    // select keeps inf * e + inf from giving NaN).
    template<Real R>
    [[nodiscard]] VX_INLINE R cody_exp_pos_sq(const R& y) noexcept {
        const R p = y * y;
        const R e = fma(y, y, -p);
        const R r = lbr_exp(p);
        return select(r == R(std::numeric_limits<double>::infinity()), r, fma(r, e, r));
    }


    // The bits of a double, a gathered table read and the conversions, for a double or a batch.
    template<Real R>
    struct ErfcxBits;
    template<>
    struct ErfcxBits<double> {
        using U = std::uint64_t;
        VX_INLINE static U bits(double y) noexcept { return std::bit_cast<U>(y); }
        VX_INLINE static double from_bits(U u) noexcept { return std::bit_cast<double>(u); }
        VX_INLINE static double load(const double* p, U i) noexcept { return p[i]; }
    };
    template<class Abi>
    struct ErfcxBits<Batch<double, Abi>> {
        using U = Batch<std::uint64_t, Abi>;
        VX_INLINE static U bits(const Batch<double, Abi>& y) noexcept { return bit_cast<std::uint64_t>(y); }
        VX_INLINE static Batch<double, Abi> from_bits(const U& u) noexcept { return bit_cast<double>(u); }
        VX_INLINE static Batch<double, Abi> load(const double* p, const U& i) noexcept { return gather(p, i); }
    };

    // erfcx(y) for 1/4 <= y < 32 without a division: 16 pieces per binade, read from the bits of y (exponent and the
    // top 4 mantissa bits), each a polynomial of degree 8 in t = 2 m - 3, m in [1, 2) the double of the remaining
    // mantissa bits (exact). It replaces Cody's Table II (y <= 4, a rational of degree 8 / 8) and Table III below
    // 32. Coefficients from tools/ref/gen_erfcx_pieces.py (erfcx_tables.hpp): at most 1.03 eps of relative error,
    // 1.15 ulp against long double (test_black.cpp). Outside [1/4, 32) the index leaves the table: callers select y
    // into it.
    template<Real R>
    [[nodiscard]] VX_INLINE R erfcx_pieces(const R& y) noexcept {
        namespace p = erfcx_pieces_;
        using X = ErfcxBits<R>;
        using U = typename X::U;
        const U b = X::bits(y);
        const U piece = (b >> (52 - p::sub_log2)) - U(std::uint64_t(1023 + p::k_lo) << p::sub_log2);
        const U base = (piece << 3) + piece; // piece * (deg + 1), deg = 8
        static_assert(p::deg == 8);
        const R t = R(2.0) * X::from_bits(((b << p::sub_log2) & U(0x000fffffffffffffULL)) | U(0x3ff0000000000000ULL)) -
                    R(3.0);
        // c0 + t r(t), r of degree 7 by Estrin: 4 dependent fma instead of Horner's 8 (erfcx is on the critical
        // path of every price), and the last rounding is still that of c0 + t r, as in Horner (|c1 t| < c0 / 100, so
        // r's own roundings hardly show; Estrin down to c0 measured 1.63 eps against Horner's 1.03).
        const auto c = [&](int q) { return X::load(p::coef + q, base); };
        const R t2 = t * t;
        const R t4 = t2 * t2;
        const R lo = fma(fma(c(4), t, c(3)), t2, fma(c(2), t, c(1)));
        const R hi = fma(fma(c(8), t, c(7)), t2, fma(c(6), t, c(5)));
        return fma(fma(hi, t4, lo), t, c(0));
    }

    // erfcx(y) for y > 0.46875 (and NaN): the pieces below 32, Cody's Table III above.
    template<Real R>
    [[nodiscard]] VX_INLINE R erfcx_positive_tail(const R& y) noexcept {
        if constexpr (std::same_as<R, double>) {
            return y < erfcx_pieces_::y_hi ? erfcx_pieces(y) : cody_erfcx_large(y);
        } else {
            const MaskOf<R> m_tab = y < R(erfcx_pieces_::y_hi);
            R out = erfcx_pieces(select(m_tab, y, R(1.0)));
            if (any_of(!m_tab)) {
                out = select(m_tab, out, cody_erfcx_large(select(m_tab, R(40.0), y)));
            }
            return out;
        }
    }

    // erfcx(y) for y > 0.46875 in the lanes of `m_mid` (y <= 4) and `m_large` (y > 4, and NaN): erfcx_positive_tail;
    // 0 in the others.
    template<Real R>
    [[nodiscard]] VX_INLINE R cody_erfcx_positive(const R& y, const MaskOf<R>& m_mid,
                                                  const MaskOf<R>& m_large) noexcept {
        const MaskOf<R> m = m_mid | m_large;
        return select(m, erfcx_positive_tail(select(m, y, R(1.0))), R(0.0));
    }

    // Scaled complementary error function erfcx(x) = exp(x^2) * erfc(x).
    template<Real R>
    [[nodiscard]] inline R erfcx_cody(const R& x) noexcept {
        if constexpr (std::same_as<R, double>) {
            const double y = abs(x);
            if (y <= k_cody_threshold) {
                return lbr_exp(x * x) * (1.0 - cody_erf_small(x));
            }
            if (x == -std::numeric_limits<double>::infinity()) {
                return std::numeric_limits<double>::infinity();
            }
            const double pos = erfcx_positive_tail(y);
            return x < 0.0 ? 2.0 * cody_exp_pos_sq(y) - pos : pos;
        }
        const R k_inf = R(std::numeric_limits<double>::infinity());
        const R y = abs(x);
        const MaskOf<R> m_small = y <= R(k_cody_threshold);
        const MaskOf<R> m_neg_inf = x == -k_inf;
        const MaskOf<R> m_mid = (!m_small) & (y <= R(k_cody_four));
        const MaskOf<R> m_large = !(m_small | m_mid); // includes NaN
        const MaskOf<R> m_neg_big = (x < R(0.0)) & (!m_small) & (!m_neg_inf);

        R out = R(0.0);
        if (any_of(m_small)) {
            const R xs = select(m_small, x, R(0.0));
            out = select(m_small, lbr_exp(xs * xs) * (R(1.0) - cody_erf_small(xs)), out);
        }
        R pos = cody_erfcx_positive(y, m_mid, m_large);
        if (any_of(m_neg_big)) {
            const R yn = select(m_neg_big, y, R(1.0));
            pos = select(m_neg_big, R(2.0) * cody_exp_pos_sq(yn) - pos, pos);
        }
        pos = select(m_neg_inf, k_inf, pos);
        return select(m_small, out, pos);
    }

    // erfc(|x|) for 0.46875 < |x| < 27.3 in the lanes of m_mid | m_large (see cody_erfcx_positive).
    template<Real R>
    [[nodiscard]] inline R cody_erfc_tail(const R& y, const MaskOf<R>& m_mid, const MaskOf<R>& m_large) noexcept {
        const R scaled = cody_erfcx_positive(y, m_mid, m_large);
        return scaled * cody_exp_neg_sq(select(m_mid | m_large, y, R(1.0)));
    }

    // Complementary error function erfc(x).
    template<Real R>
    [[nodiscard]] inline R erfc_cody(const R& x) noexcept {
        if constexpr (std::same_as<R, double>) {
            const double y = abs(x);
            if (y <= k_cody_threshold) {
                return 1.0 - cody_erf_small(x);
            }
            if (y >= k_cody_erfc_cutoff) {
                return x < 0.0 ? 2.0 : 0.0;
            }
            const double tail = erfcx_positive_tail(y) * cody_exp_neg_sq(y);
            return x < 0.0 ? 2.0 - tail : tail;
        }
        const R y = abs(x);
        const MaskOf<R> m_small = y <= R(k_cody_threshold);
        const MaskOf<R> m_cut = (!m_small) & (y >= R(k_cody_erfc_cutoff));
        const MaskOf<R> m_mid = (!m_small) & (!m_cut) & (y <= R(k_cody_four));
        const MaskOf<R> m_large = !(m_small | m_cut | m_mid); // includes NaN
        const MaskOf<R> m_neg = x < R(0.0);

        R out = R(0.0);
        if (any_of(m_small)) {
            out = select(m_small, R(1.0) - cody_erf_small(select(m_small, x, R(0.0))), out);
        }
        if (any_of(m_cut)) {
            out = select(m_cut, select(m_neg, R(2.0), R(0.0)), out);
        }
        const MaskOf<R> m_tail = m_mid | m_large;
        if (any_of(m_tail)) {
            const R tail = cody_erfc_tail(y, m_mid, m_large);
            out = select(m_tail, select(m_neg, R(2.0) - tail, tail), out);
        }
        return out;
    }

    // Error function erf(x).
    template<Real R>
    [[nodiscard]] inline R erf_cody(const R& x) noexcept {
        const R y = abs(x);
        const MaskOf<R> m_small = y <= R(k_cody_threshold);
        const MaskOf<R> m_cut = (!m_small) & (y >= R(k_cody_erfc_cutoff));
        const MaskOf<R> m_mid = (!m_small) & (!m_cut) & (y <= R(k_cody_four));
        const MaskOf<R> m_large = !(m_small | m_cut | m_mid); // includes NaN
        const MaskOf<R> m_neg = x < R(0.0);

        R out = R(0.0);
        if (any_of(m_small)) {
            out = select(m_small, cody_erf_small(select(m_small, x, R(0.0))), out);
        }
        if (any_of(m_cut)) {
            out = select(m_cut, copysign(R(1.0), x), out);
        }
        const MaskOf<R> m_tail = m_mid | m_large;
        if (any_of(m_tail)) {
            const R mag = R(1.0) - cody_erfc_tail(y, m_mid, m_large);
            out = select(m_tail, select(m_neg, -mag, mag), out);
        }
        return out;
    }

} // namespace math::detail
VX_TARGET_END
