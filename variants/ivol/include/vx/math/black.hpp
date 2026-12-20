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

/// Undiscounted Black (1976) option pricing, normalised Black, vega, implied Black volatility
/// (Peter Jaeckel's "Let's Be Rational", 2024 reference, revision 1520), and manual adjoints
/// for reverse-mode automatic differentiation.
///
/// Convention: q = +1 for a call, q = -1 for a put. Only the sign is read: q < 0 is a put, and every other q (+0, -0
/// and NaN included) is a call, so a 0/1 put flag must be mapped to -1/+1 by the caller.
/// Normalised variables: x = ln(F / K), s = sigma * sqrt(t), beta = price / sqrt(F * K).
///
/// Every function accepts `vx::Real` (`double` or any `Batch<double, Abi>`). On batches, each region is evaluated only
/// when some lane needs it and blended with `select` (a branch on a `double`), so a lane gives the bits of the `double`
/// call with its inputs, whatever its neighbours and its position, and `Pair<A>` gives the bits of `A`.

#include "vx/math.hpp"
#include "vx/math/detail/erfcx.hpp"
#include "vx/math/detail/lbr_accurate.hpp"
#include "vx/math/detail/lets_be_rational.hpp"
#include "vx/simd/real.hpp"

#include <limits>

VX_TARGET_BEGIN
namespace math {

    /// Sentinel return values for implied volatility matching Jaeckel's reference.
    inline constexpr double k_implied_vol_below_intrinsic = -std::numeric_limits<double>::max();
    inline constexpr double k_implied_vol_above_maximum = std::numeric_limits<double>::max();

    /// Normalised Black price b(x, s, q) = Black(F, K, sigma, t, q) / sqrt(F * K).
    /// Adapted from NormalisedBlack (lets_be_rational.cpp lines 1520-1524).
    template<Real R>
    [[nodiscard]] inline R normalised_black(R x, R s, R q) noexcept {
        const MaskOf<R> m_atm = x == R(0.0);
        const MaskOf<R> m_pos_s = (!m_atm) & (s > R(0.0));
        const R theta_x = select(q < R(0.0), -x, x);
        R out = detail::normalised_intrinsic(theta_x);
        if (any_of(m_atm)) {
            out = select(m_atm, detail::erf_cody(R(0.5 * detail::k_lbr_inv_sqrt_two) * s), out);
        }
        if (any_of(m_pos_s)) {
            const R otm =
                detail::normalised_black_otm(select(m_pos_s, -abs(x), R(-1.0)), select(m_pos_s, s, R(1.0)), m_pos_s);
            out = select(m_pos_s, out + otm, out);
        }
        return select(is_nan(s), s, out);
    }

    /// Undiscounted Black (1976) option price on forward `forward` with strike `strike`,
    /// volatility `sigma`, time to expiry `t`, and call/put flag `q` (+1 call, -1 put).
    /// Domain: forward > 0, strike > 0, sigma >= 0, t >= 0, with F/K and K/F finite and nonzero; sigma = 0 or t = 0
    /// gives the intrinsic value. Outside it the result is unspecified (a negative sigma is not mirrored).
    /// Adapted from Black (lets_be_rational.cpp lines 1526-1532).
    template<Real R>
    [[nodiscard]] inline R black(R forward, R strike, R sigma, R t, R q) noexcept {
        const R s = sigma * sqrt(t);
        const MaskOf<R> m_atm = strike == forward;
        const MaskOf<R> m_pos_s = (!m_atm) & (s > R(0.0));
        R out = max(R(0.0), select(q < R(0.0), strike - forward, forward - strike));
        if (any_of(m_atm)) {
            out = select(m_atm, forward * detail::erf_cody(R(0.5 * detail::k_lbr_inv_sqrt_two) * s), out);
        }
        if (any_of(m_pos_s)) {
            const R x = -abs(detail::lbr_log(select(m_pos_s, forward / strike, R(0.5))));
            const R otm = detail::normalised_black_otm(x, select(m_pos_s, s, R(1.0)), m_pos_s);
            out = select(m_pos_s, out + (sqrt(forward) * sqrt(strike)) * otm, out);
        }
        return select(is_nan(s), s, out);
    }

    /// Normalised vega db(x, s) / ds = exp(-0.5 * ((x/s)^2 + (s/2)^2)) / sqrt(2 * pi).
    /// Adapted from NormalisedVega (lets_be_rational.cpp lines 1557-1564).
    template<Real R>
    [[nodiscard]] inline R normalised_vega(R x, R s) noexcept {
        const R ax = abs(x);
        const MaskOf<R> m_atm = ax <= R(0.0);
        const MaskOf<R> m_zero = (!m_atm) & ((s <= R(0.0)) | (s <= ax * R(detail::k_lbr_sqrt_dbl_min)));
        const MaskOf<R> m_gen = !(m_atm | m_zero);
        R out = R(0.0);
        if (any_of(m_atm)) {
            out = select(m_atm, R(detail::k_lbr_inv_sqrt_two_pi) * detail::lbr_exp(R(-0.125) * s * s), out);
        }
        if (any_of(m_gen)) {
            out = select(m_gen, detail::normalised_vega_core(select(m_gen, x, R(0.0)), select(m_gen, s, R(1.0))), out);
        }
        return out;
    }

    /// Black (1976) vega dBlack / dsigma.
    /// Adapted from Vega (lets_be_rational.cpp line 1566).
    template<Real R>
    [[nodiscard]] inline R vega(R forward, R strike, R sigma, R t) noexcept {
        const R sqrt_t = sqrt(t);
        return (sqrt(forward) * sqrt(strike)) * normalised_vega(detail::lbr_log(forward / strike), sigma * sqrt_t) *
               sqrt_t;
    }

    /// Normalised implied Black volatility s = sigma * sqrt(t) solving normalised_black(x, s, q) = beta.
    /// Returns k_implied_vol_below_intrinsic if beta < intrinsic, k_implied_vol_above_maximum if beta >= b_max, and
    /// NaN for a NaN input. Domain: |x| <= 1200 (beyond, a beta far below b_max can give NaN; implied_black_volatility
    /// never goes there, since |ln(F/K)| <= 745 for doubles).
    /// Adapted from NormalisedImpliedBlackVolatility (lets_be_rational.cpp lines 1552-1555).
    template<Real R>
    [[nodiscard]] inline R normalised_implied_black_volatility(R beta, R x, R q) noexcept {
        const R theta_x = select(q < R(0.0), -x, x);
        return detail::lets_be_rational_otm(beta - detail::normalised_intrinsic(theta_x), -abs(x));
    }

    namespace detail {
        /// The normalised inputs of implied_black_volatility: beta = (price - intrinsic) / sqrt(F * K) and
        /// theta_x = -|ln(F / K)|, with beta = 0 and theta_x = 0 where the price is at least the maximum (F for a call,
        /// K for a put; `above` is set there).
        template<Real R>
        VX_INLINE void implied_black_inputs(const R& price, const R& forward, const R& strike, const R& q, R& beta,
                                            R& theta_x, MaskOf<R>& above) noexcept {
            // A NaN input, or a forward or strike that is not positive, gives NaN (through beta), never a sentinel.
            const MaskOf<R> m_valid = (forward > R(0.0)) & (strike > R(0.0)) & !is_nan(price);
            above = m_valid & (price >= select(q < R(0.0), strike, forward));
            const R mu = select(q < R(0.0), strike - forward, forward - strike);
            beta = select(!above, select(mu > R(0.0), price - mu, price) / (sqrt(forward) * sqrt(strike)), R(0.0));
            beta = select(m_valid, beta, R(std::numeric_limits<double>::quiet_NaN()));
            theta_x = -abs(lbr_log(select(!above, forward / strike, R(1.0))));
        }

        /// sigma = s / sqrt(t) from the normalised solution s, keeping the sentinels (unscaled) and 0, and the
        /// above-maximum sentinel where `above` is set.
        template<Real R>
        [[nodiscard]] VX_INLINE R implied_black_volatility_from_normalised(const R& s, const R& t,
                                                                           const MaskOf<R>& above) noexcept {
            const MaskOf<R> m_sentinel =
                above | (s == R(k_lbr_below_intrinsic)) | (s == R(k_lbr_above_maximum));
            const MaskOf<R> m_zero = (!m_sentinel) & (s == R(0.0));
            const R scaled = s / sqrt(select(!(m_sentinel | m_zero), t, R(1.0)));
            R out = select(m_zero, R(0.0), scaled);
            return select(m_sentinel, select(above, R(k_lbr_above_maximum), s), out);
        }
    } // namespace detail

    /// Implied Black volatility sigma solving black(forward, strike, sigma, t, q) = price.
    /// Returns k_implied_vol_below_intrinsic if price < intrinsic, k_implied_vol_above_maximum if
    /// price >= maximum option value (F for a call, K for a put), 0 at the intrinsic value, and NaN if an input is NaN or
    /// forward or strike is not positive. Sentinel values are returned unscaled (not divided by sqrt(t), which would
    /// overflow to +-inf for t < 1). Domain: t > 0, and F/K and K/F finite and nonzero (x = ln(F/K) is taken from the
    /// quotient, the accurate form near the money).
    /// Adapted from ImpliedBlackVolatility (lets_be_rational.cpp lines 1545-1550).
    template<Real R>
    [[nodiscard]] inline R implied_black_volatility(R price, R forward, R strike, R t, R q) noexcept {
        R beta, theta_x;
        MaskOf<R> above;
        detail::implied_black_inputs(price, forward, strike, q, beta, theta_x, above);
        return detail::implied_black_volatility_from_normalised(detail::lets_be_rational_otm(beta, theta_x), t, above);
    }

    /// Reverse-mode adjoints of implied_black_volatility with respect to its inputs (price, forward, strike, t).
    template<Real R>
    struct ImpliedBlackVolatilityAdjoint {
        R price;
        R forward;
        R strike;
        R t;
    };

    /// Manual backward pass for implied_black_volatility via the implicit-function theorem:
    ///   price_bar   =  sigma_bar / vega
    ///   forward_bar = -sigma_bar * (dB/dF) / vega = -sigma_bar * (q / (F * sqrt(t))) * sqrt(pi/2) * erfcx(-q*d1/sqrt(2))
    ///   strike_bar  = -sigma_bar * (dB/dK) / vega =  sigma_bar * (q / (K * sqrt(t))) * sqrt(pi/2) * erfcx(-q*d2/sqrt(2))
    ///   t_bar       = -sigma_bar * sigma / (2 * t)
    ///
    /// Using erfcx cancels the Gaussian factor exp(-0.5*(h^2 + u^2)) and sqrt(F*K) analytically,
    /// so forward_bar and strike_bar stay accurate deep out of the money where vega underflows.
    /// `sigma` is the result of the forward pass, implied_black_volatility(price, forward, strike, t, q); the price itself
    /// is not needed. The arguments are in the order of black and black_adjoint. Domain: forward > 0, strike > 0, t > 0,
    /// 0 < sigma < k_implied_vol_above_maximum. Outside it (a sentinel, sigma = 0 at the intrinsic value, where the
    /// inverse has no derivative, or a NaN) all four adjoints are NaN, so a tape never carries a finite-looking value.
    template<Real R>
    [[nodiscard]] inline ImpliedBlackVolatilityAdjoint<R>
    implied_black_volatility_adjoint(R forward, R strike, R sigma, R t, R q, R sigma_bar) noexcept {
        const MaskOf<R> m_valid = (forward > R(0.0)) & (strike > R(0.0)) & (t > R(0.0)) & (sigma > R(0.0)) &
                                  (sigma < R(k_implied_vol_above_maximum));
        const R nan = R(std::numeric_limits<double>::quiet_NaN());
        const R sign = select(q < R(0.0), R(-1.0), R(1.0));
        const R sqrt_t = sqrt(t);
        const R s = sigma * sqrt_t;
        const R x = select(forward == strike, R(0.0), detail::lbr_log(forward / strike));
        const R h = x / s;
        const R u = R(0.5) * s;
        const R d1 = h + u;
        const R d2 = h - u;

        const R inv_nv = select(forward == strike,
                                R(detail::k_lbr_sqrt_two_pi) * detail::lbr_exp(R(0.125) * s * s),
                                detail::inv_normalised_vega_core(x, s));
        const R inv_vega = inv_nv / (sqrt(forward) * sqrt(strike) * sqrt_t);
        const R factor = sigma_bar * (sign * R(detail::k_lbr_sqrt_pi_over_two) / sqrt_t);
        const R z1 = (-sign * R(detail::k_lbr_inv_sqrt_two)) * d1;
        const R z2 = (-sign * R(detail::k_lbr_inv_sqrt_two)) * d2;

        return ImpliedBlackVolatilityAdjoint<R>{
            .price = select(m_valid, sigma_bar * inv_vega, nan),
            .forward = select(m_valid, -factor * detail::erfcx_cody(z1) / forward, nan),
            .strike = select(m_valid, factor * detail::erfcx_cody(z2) / strike, nan),
            .t = select(m_valid, -sigma_bar * sigma / (R(2.0) * t), nan),
        };
    }

    /// Reverse-mode adjoints of black with respect to (forward, strike, sigma, t).
    template<Real R>
    struct BlackAdjoint {
        R forward;
        R strike;
        R sigma;
        R t;
    };

    /// Manual backward pass for black(forward, strike, sigma, t, q).
    /// Domain: forward > 0, strike > 0, sigma >= 0, t > 0.
    template<Real R>
    [[nodiscard]] inline BlackAdjoint<R> black_adjoint(R forward, R strike, R sigma, R t, R q, R price_bar) noexcept {
        const R sign = select(q < R(0.0), R(-1.0), R(1.0));
        // sigma <= 0 or t <= 0: the derivatives of the intrinsic value.
        const MaskOf<R> m_deg = (sigma <= R(0.0)) | (t <= R(0.0));
        const MaskOf<R> m_itm = ((sign > R(0.0)) & (forward > strike)) | ((sign <= R(0.0)) & (forward < strike));
        const R deg_f = select(m_itm, price_bar * sign, R(0.0));
        const R deg_k = select(m_itm, -price_bar * sign, R(0.0));

        const R safe_sig = select(!m_deg, sigma, R(1.0));
        const R safe_t = select(!m_deg, t, R(1.0));
        const R sqrt_t = sqrt(safe_t);
        const R s = safe_sig * sqrt_t;
        const R x = select(forward == strike, R(0.0), detail::lbr_log(forward / strike));
        const R h = x / s;
        const R u = R(0.5) * s;
        const R d1 = h + u;
        const R d2 = h - u;

        const R db_df = sign * R(0.5) * detail::erfc_cody((-sign * R(detail::k_lbr_inv_sqrt_two)) * d1);
        const R db_dk = -sign * R(0.5) * detail::erfc_cody((-sign * R(detail::k_lbr_inv_sqrt_two)) * d2);
        const R v = (sqrt(forward) * sqrt(strike)) * normalised_vega(x, s) * sqrt_t;
        const R db_dt = v * (R(0.5) * safe_sig / safe_t);

        return BlackAdjoint<R>{
            .forward = select(m_deg, deg_f, price_bar * db_df),
            .strike = select(m_deg, deg_k, price_bar * db_dk),
            .sigma = select(m_deg, R(0.0), price_bar * v),
            .t = select(m_deg, R(0.0), price_bar * db_dt),
        };
    }

} // namespace math
VX_TARGET_END
