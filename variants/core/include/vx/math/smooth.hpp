#pragma once

/// Smoothed indicators and maxima for payoffs, on a `double` or a batch (`vx::Real`): the hat kernel and its Richardson
/// ladders (Bergomi, "Theta (and other Greeks): smooth barriers", 2018), the quintic smoothstep, the logistic step and
/// the Boltzmann soft maximum.
///
/// The hat and smoothstep families are made of exact operations only (`min`, `max`, `abs`, products and sums, each
/// rounded on its own: the products that feed sums are meant to round twice, as in Vector), so they give the same bits
/// on every width and target, and the bits of Vector's `vector/math/smooth.hpp` at 6871d591 (tests/vx/test_smooth.cpp).
/// `smooth_step` and `smooth_max` call `vx::math::exp`, so they agree across widths within its band.
///
/// NaN: the hat kernel and smoothstep map NaN to 1 and their derivatives to 0 (the x86 `min`/`max` give their second
/// operand for a NaN), as Vector does; the ladders follow from them.
///
/// Ladders over (delta, 2 delta, 4 delta), and the bias of an indicator that enters a price linearly:
///   hat                    m2 = 1/6     O(delta^2)
///   R  = (4, -1) / 3       m4 = -4/15   O(delta^4)
///   R2 = (32, -12, 1) / 21 m4 = 96/315  O(delta^4)
///   R6 = (64, -20, 1) / 45 m6 = 64/28   O(delta^6)
/// The ladders leave [0, 1] (R6 by up to 5.37 percent): where the indicator feeds a logarithm, a division, a root or a
/// survival latch, use `hat_smooth` or keep the comparison hard.

#include "vx/math.hpp"
#include "vx/simd/batch.hpp"
#include "vx/simd/real.hpp"

VX_TARGET_BEGIN
namespace math {

    /// The hat kernel H(w), a C^1 smoothed step with H(0) = 1/2: 0 for w <= -1, (1 + w)^2 / 2 on [-1, 0],
    /// 1 - (1 - w)^2 / 2 on [0, 1], 1 for w >= 1. NaN gives 1.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat(const R& w) noexcept {
        const R cw = max(R(-1.0), min(w, R(1.0)));
        return R(0.5) + cw * (R(1.0) - R(0.5) * abs(cw));
    }

    /// H'(w) = max(0, 1 - |w|). NaN gives 0.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_deriv(const R& w) noexcept {
        return max(R(1.0) - abs(w), R(0.0));
    }

    /// H(x / delta) and its derivative in x.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth(const R& x, const R& delta) noexcept {
        return hat(x / delta);
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_deriv(const R& x, const R& delta) noexcept {
        return hat_deriv(x / delta) / delta;
    }

    /// The fourth-order ladder (4 H(w) - H(w/2)) / 3, w = x / delta.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r(const R& x, const R& delta) noexcept {
        const R w = x / delta;
        return (R(4.0) * hat(w) - hat(w * R(0.5))) * R(1.0 / 3.0);
    }
    /// The fourth-order ladder (32 H(w) - 12 H(w/2) + H(w/4)) / 21.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r2(const R& x, const R& delta) noexcept {
        const R w = x / delta;
        return (R(32.0) * hat(w) - R(12.0) * hat(w * R(0.5)) + hat(w * R(0.25))) * R(1.0 / 21.0);
    }
    /// The sixth-order ladder (64 H(w) - 20 H(w/2) + H(w/4)) / 45; range [-0.05366, 1.05366].
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r6(const R& x, const R& delta) noexcept {
        const R w = x / delta;
        return (R(64.0) * hat(w) - R(20.0) * hat(w * R(0.5)) + hat(w * R(0.25))) * R(1.0 / 45.0);
    }

    /// The sixth-order ladder in 20 operations after w = x / delta (Vector's `HatSmoothR6` opcode; the same function as
    /// `hat_smooth_r6`, not the same bits). With r_k = max(1 - |w| / k, 0) for k = 1, 2, 4 and the coefficients summing
    /// to 45, g(w) = 1/2 + sgn(w) (1/2 - q) with q = (64 r1^2 - 20 r2^2 + r4^2) / 90, so g(w) = q for w < 0 and 1 - q
    /// otherwise (picked, not built as 1/2 +- p, which would lose the relative accuracy of the small tail values):
    ///   a = |w|; m_k = min(a / k - 1, 0) = -r_k exactly; q = ((m1^2 K1 + m2^2 K2) + m4^2 K4), K = 32/45, -10/45, 1/90.
    /// Exactly 0 for w <= -4 and 1 for w >= 4; K1 + K2 + K4 rounds to 1/2, so w = +-0 gives 1/2. Range
    /// [-326/6075, 6401/6075]. NaN: every m_k is 0 (`min` gives its second operand), q = 0 and `w < 0` is false: 1.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r6_sq(const R& x, const R& delta) noexcept {
        const R w = x / delta;
        const R a = abs(w);
        const R zero(0.0), one(1.0);
        const R m1 = min(a - one, zero);
        const R m2 = min(a * R(0.5) - one, zero);
        const R m4 = min(a * R(0.25) - one, zero);
        R q = (m1 * m1) * R(32.0 / 45.0);
        q = q + (m2 * m2) * R(-10.0 / 45.0);
        q = q + (m4 * m4) * R(1.0 / 90.0);
        return select(w < zero, q, one - q);
    }

    /// The two-hat fourth-order ladder (4 H(w) - H(w/2)) / 3 in the form of `hat_smooth_r6_sq` (Vector's
    /// `HatSmoothR2b`): q = r1^2 K1 + r2^2 K2, K1 = 2/3, K2 = -1/6. Exactly 0 for w <= -2 and 1 for w >= 2, 1/2 at +-0,
    /// range
    /// [-2/45, 47/45]. NaN gives 1.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r2b_sq(const R& x, const R& delta) noexcept {
        const R w = x / delta;
        const R a = abs(w);
        const R zero(0.0), one(1.0);
        const R m1 = min(a - one, zero);
        const R m2 = min(a * R(0.5) - one, zero);
        R q = (m1 * m1) * R(2.0 / 3.0);
        q = q + (m2 * m2) * R(-1.0 / 6.0);
        return select(w < zero, q, one - q);
    }

    /// The derivatives in x of the ladders.
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r_deriv(const R& x, const R& delta) noexcept {
        const R inv_d = R(1.0) / delta;
        const R w = x * inv_d;
        return (R(4.0) * hat_deriv(w) - R(0.5) * hat_deriv(w * R(0.5))) * inv_d * R(1.0 / 3.0);
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r2_deriv(const R& x, const R& delta) noexcept {
        const R inv_d = R(1.0) / delta;
        const R w = x * inv_d;
        return (R(32.0) * hat_deriv(w) - R(6.0) * hat_deriv(w * R(0.5)) + R(0.25) * hat_deriv(w * R(0.25))) * inv_d *
               R(1.0 / 21.0);
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R hat_smooth_r6_deriv(const R& x, const R& delta) noexcept {
        const R inv_d = R(1.0) / delta;
        const R w = x * inv_d;
        return (R(64.0) * hat_deriv(w) - R(10.0) * hat_deriv(w * R(0.5)) + R(0.25) * hat_deriv(w * R(0.25))) * inv_d *
               R(1.0 / 45.0);
    }

    /// The quintic smoothstep (C^2): S(w) = 1/2 + w (15/16 + w^2 (-5/8 + (3/16) w^2)) on [-1, 1], 0 below, 1 above;
    /// S'(w) = (15/16) (1 - w^2)^2, with 1 - w^2 one fused operation. NaN gives S = 1 and S' = 0.
    template<Real R>
    [[nodiscard]] VX_INLINE R smoothstep(const R& w) noexcept {
        const R cw = max(R(-1.0), min(w, R(1.0)));
        const R w2 = cw * cw;
        const R poly = R(15.0 / 16.0) + w2 * (R(-5.0 / 8.0) + R(3.0 / 16.0) * w2);
        return R(0.5) + cw * poly;
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R smoothstep_deriv(const R& w) noexcept {
        const R cw = max(R(-1.0), min(w, R(1.0)));
        const R d = fma(-cw, cw, R(1.0));
        // A NaN w gives cw = 1 (min(NaN, 1) = 1, then max(-1, 1) = 1), so d = 0 and the derivative 0.
        return R(15.0 / 16.0) * d * d;
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R smoothstep_smooth(const R& x, const R& delta) noexcept {
        return smoothstep(x / delta);
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R smoothstep_smooth_deriv(const R& x, const R& delta) noexcept {
        return smoothstep_deriv(x / delta) / delta;
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R smoothstep_smooth_r6(const R& x, const R& delta) noexcept {
        const R w = x / delta;
        return (R(64.0) * smoothstep(w) - R(20.0) * smoothstep(w * R(0.5)) + smoothstep(w * R(0.25))) * R(1.0 / 45.0);
    }
    template<Real R>
    [[nodiscard]] VX_INLINE R smoothstep_smooth_r6_deriv(const R& x, const R& delta) noexcept {
        const R inv_d = R(1.0) / delta;
        const R w = x * inv_d;
        return (R(64.0) * smoothstep_deriv(w) - R(10.0) * smoothstep_deriv(w * R(0.5)) +
                R(0.25) * smoothstep_deriv(w * R(0.25))) *
               inv_d * R(1.0 / 45.0);
    }

    /// The logistic step 1 / (1 + e^(-k x)): 1/2 at x = 0, 0 and 1 at the ends (e^(-k x) overflows to +inf, giving +0).
    template<Real R>
    [[nodiscard]] VX_INLINE R smooth_step(const R& x, const R& k) noexcept {
        const R one(1.0);
        return one / (one + exp(-k * x));
    }

    /// The Boltzmann soft maximum (a e^(k a) + b e^(k b)) / (e^(k a) + e^(k b)), at most max(a, b), computed with the
    /// exponents shifted by m = max(a, b) so that neither overflows: e_x = e^((x - m) k), (b e_b + a e_a) / (e_a + e_b)
    /// with the numerator one `fma`.
    template<Real R>
    [[nodiscard]] VX_INLINE R smooth_max(const R& a, const R& b, const R& k) noexcept {
        const R m = max(a, b);
        const R ea = exp((a - m) * k);
        const R eb = exp((b - m) * k);
        return fma(b, eb, a * ea) / (ea + eb);
    }

} // namespace math
VX_TARGET_END
