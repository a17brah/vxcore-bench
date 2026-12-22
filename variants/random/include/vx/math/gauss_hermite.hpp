#pragma once

/// Probabilists' Gauss-Hermite quadrature, `∫ f(z) φ(z) dz ≈ Σ_i w_i f(x_i)`, exact to degree 2n - 1. Nodes are found
/// by Newton's method on the orthonormal Hermite recurrence (physicists' weight, Numerical Recipes `gauher`), then
/// `x_p = √2 · x`, `w_p = w / √π`, ascending. Used by the collocation quanto with small n (≲ 30).
///
/// The arithmetic is Vector's (`vector/math/gauss_hermite.hpp`), operation for operation, so the results are its bits,
/// except the middle node of an odd rule, which is exactly +0 here (Vector leaves a Newton residual near 1e-37). The
/// nodes are strictly ascending and symmetric (`x[i] == -x[n - 1 - i]`), the weights are symmetric and sum to 1 within
/// a few ulp (n = 1 gives 1 - 2 ulp, as Vector does), and n == 0 returns empty vectors.

#include "vx/base/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

VX_TARGET_BEGIN
namespace math {

    struct GaussHermite {
        std::vector<double> x; ///< nodes, ascending
        std::vector<double> w; ///< weights, Σ w = 1
    };

    [[nodiscard]] inline GaussHermite gauss_hermite(const std::size_t n) {
        constexpr double pim4 = 0.7511255444649425; // π^(−1/4)
        const auto nd = static_cast<double>(n);
        std::vector<double> x(n, 0.0), w(n, 0.0);
        double z = 0.0;
        for (std::size_t i = 0; i < (n + 1) / 2; ++i) {
            if (i == 0) {
                z = std::sqrt(2.0 * nd + 1.0) - 1.85575 * std::pow(2.0 * nd + 1.0, -0.16667);
            } else if (i == 1) {
                z -= 1.14 * std::pow(nd, 0.426) / z;
            } else if (i == 2) {
                z = 1.86 * z - 0.86 * x[0];
            } else if (i == 3) {
                z = 1.91 * z - 0.91 * x[1];
            } else {
                z = 2.0 * z - x[i - 2];
            }
            double pp = 0.0;
            for (int it = 0; it < 100; ++it) {
                double p1 = pim4, p2 = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    const double p3 = p2;
                    p2 = p1;
                    const auto jd = static_cast<double>(j);
                    p1 = z * std::sqrt(2.0 / (jd + 1.0)) * p2 - std::sqrt(jd / (jd + 1.0)) * p3;
                }
                pp = std::sqrt(2.0 * nd) * p2;
                const double z1 = z;
                z = z1 - p1 / pp;
                if (std::abs(z - z1) <= 1e-15 * std::max(1.0, std::abs(z))) {
                    break;
                }
            }
            // The middle node of an odd rule is 0 by symmetry; Newton stops at a residual near 1e-37 there, which is
            // set to +0 (the one departure from Vector's bits). The mirror goes first so the middle node keeps +0.
            if (2 * i + 1 == n) {
                z = 0.0;
            }
            x[n - 1 - i] = -z;
            x[i] = z;
            w[i] = w[n - 1 - i] = 2.0 / (pp * pp);
        }
        GaussHermite out;
        out.x.resize(n);
        out.w.resize(n);
        constexpr double sqrt2 = 1.4142135623730950488, inv_sqrt_pi = 0.56418958354775628695;
        for (std::size_t i = 0; i < n; ++i) { // NR orders them descending
            out.x[i] = sqrt2 * x[n - 1 - i];
            out.w[i] = inv_sqrt_pi * w[n - 1 - i];
        }
        return out;
    }

} // namespace math
VX_TARGET_END
