#pragma once

/// Tridiagonal systems, on a `double` or a batch (`vx::Real`).
///
/// `thomas_solve`, `thomas_solve_transpose` and `tridiagonal_apply` take the bands themselves as `R[n]`: with a batch,
/// every lane is its own system (the line sweeps of an ADI scheme, a batch of 1D calibrations). `TridiagonalLu`
/// factors one system in `double` once and applies it to many right-hand sides, a `double` or a batch of W of them.
///
/// The arithmetic is Vector's (`vector/math/tridiag.hpp`), operation for operation, with each operation rounded on
/// its own (the per-target `-ffp-contract=off`) and the fused steps written as `fma`; every lane of a batch gives the
/// bits of the `double` call on its system (tests/vx/linalg_checks.cpp). None of them pivots: the Thomas algorithm
/// assumes a system that does not need it (diagonally dominant, or symmetric positive definite).

#include "vx/base/error.hpp"
#include "vx/simd/batch.hpp"
#include "vx/simd/real.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

VX_TARGET_BEGIN
namespace math {

    /// Solves `A x = d`, A tridiagonal: row i is `a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i]` (`a[0]` and `c[n-1]`
    /// are not read). `cprime` is scratch of n elements. `x` may be `d`. Nothing is checked: a zero pivot gives
    /// infinities or NaN.
    template<Real R>
    void thomas_solve(const R* a, const R* b, const R* c, const R* d, R* x, R* cprime, std::size_t n) noexcept {
        if (n == 0) {
            return;
        }
        R m = b[0];
        cprime[0] = c[0] / m;
        x[0] = d[0] / m;
        for (std::size_t i = 1; i < n; ++i) {
            m = b[i] - a[i] * cprime[i - 1];
            cprime[i] = c[i] / m;
            x[i] = (d[i] - a[i] * x[i - 1]) / m;
        }
        for (std::size_t i = n - 1; i-- > 0;) {
            x[i] = x[i] - cprime[i] * x[i + 1];
        }
    }

    /// Solves `A^T x = d` for the A of `thomas_solve` (the adjoint of that solve): row i of A^T is
    /// `c[i-1] x[i-1] + b[i] x[i] + a[i+1] x[i+1]`. Same conventions as `thomas_solve`.
    template<Real R>
    void thomas_solve_transpose(const R* a, const R* b, const R* c, const R* d, R* x, R* cprime,
                                std::size_t n) noexcept {
        if (n == 0) {
            return;
        }
        R m = b[0];
        cprime[0] = (n > 1 ? a[1] : R(0.0)) / m;
        x[0] = d[0] / m;
        for (std::size_t i = 1; i < n; ++i) {
            const R sub = c[i - 1];
            m = b[i] - sub * cprime[i - 1];
            cprime[i] = (i + 1 < n ? a[i + 1] : R(0.0)) / m;
            x[i] = (d[i] - sub * x[i - 1]) / m;
        }
        for (std::size_t i = n - 1; i-- > 0;) {
            x[i] = x[i] - cprime[i] * x[i + 1];
        }
    }

    /// `y = A x` for the A of `thomas_solve` (the explicit half of a theta step). `y` must not alias `x`.
    template<Real R>
    void tridiagonal_apply(const R* a, const R* b, const R* c, const R* x, R* y, std::size_t n) noexcept {
        if (n == 0) {
            return;
        }
        if (n == 1) {
            y[0] = b[0] * x[0];
            return;
        }
        y[0] = b[0] * x[0] + c[0] * x[1];
        for (std::size_t i = 1; i + 1 < n; ++i) {
            y[i] = a[i] * x[i - 1] + b[i] * x[i] + c[i] * x[i + 1];
        }
        y[n - 1] = a[n - 1] * x[n - 2] + b[n - 1] * x[n - 1];
    }

    /// The LU factorisation of one tridiagonal matrix, kept to solve with many right-hand sides, and with the
    /// transpose (the adjoint of a solve is a solve with the transpose).
    class TridiagonalLu {
      public:
        /// The cancellation a pivot may suffer: a pivot `diag[i] - m upper[i-1]` at or below this times
        /// `|diag[i]| + |m upper[i-1]|` has lost its digits and is refused.
        static constexpr double k_pivot_tolerance = 1e-14;

        TridiagonalLu() = default;

        /// Factors the matrix with sub-diagonal `lower` (n - 1), diagonal `diag` (n) and super-diagonal `upper`
        /// (n - 1); row i is `lower[i-1] x[i-1] + diag[i] x[i] + upper[i] x[i+1]`. Throws `vx::Error` `array.empty` for
        /// n = 0, `array.size_mismatch` for bands of the wrong sizes, and `math.singular` for a pivot that is zero,
        /// not finite, or lost to cancellation (see `k_pivot_tolerance`; the test is relative to the row, so it does
        /// not depend on the scale of the matrix). On a throw the object is left empty.
        TridiagonalLu(std::span<const double> lower, std::span<const double> diag, std::span<const double> upper) {
            factorize(lower, diag, upper);
        }

        void factorize(std::span<const double> lower, std::span<const double> diag, std::span<const double> upper) {
            const std::size_t n = diag.size();
            multiplier_.clear();
            upper_.clear();
            inv_diag_.clear();
            if (n == 0) {
                errors::throw_empty("vx::math::TridiagonalLu");
            }
            if (lower.size() != n - 1) {
                errors::throw_size_mismatch("vx::math::TridiagonalLu", n - 1, lower.size());
            }
            if (upper.size() != n - 1) {
                errors::throw_size_mismatch("vx::math::TridiagonalLu", n - 1, upper.size());
            }
            std::vector<double> multiplier(lower.begin(), lower.end());
            std::vector<double> inv_diag(n, 0.0);
            if (!(std::isfinite(diag[0]) && diag[0] != 0.0)) {
                errors::throw_singular("vx::math::TridiagonalLu", 0);
            }
            inv_diag[0] = 1.0 / diag[0];
            for (std::size_t i = 1; i < n; ++i) {
                const double m = multiplier[i - 1] * inv_diag[i - 1];
                multiplier[i - 1] = m;
                const double pivot = fma(-m, upper[i - 1], diag[i]);
                const double scale = std::abs(diag[i]) + std::abs(m * upper[i - 1]);
                if (!(std::isfinite(pivot) && std::abs(pivot) > k_pivot_tolerance * scale)) {
                    errors::throw_singular("vx::math::TridiagonalLu", i);
                }
                inv_diag[i] = 1.0 / pivot;
            }
            multiplier_ = std::move(multiplier);
            upper_.assign(upper.begin(), upper.end());
            inv_diag_ = std::move(inv_diag);
        }

        /// The order n of the factored matrix; 0 before a factorisation.
        [[nodiscard]] std::size_t size() const noexcept { return inv_diag_.size(); }

        /// `out = A^-1 rhs`. With a batch, each lane is its own right-hand side. `out` may be `rhs`. Throws
        /// `array.size_mismatch` unless both have `size()` elements.
        template<Real R>
        void solve(std::span<const R> rhs, std::span<R> out) const {
            const std::size_t n = check(rhs.size(), out.size(), "vx::math::TridiagonalLu::solve");
            out[0] = rhs[0];
            for (std::size_t i = 1; i < n; ++i) {
                out[i] = fma(-R(multiplier_[i - 1]), out[i - 1], rhs[i]);
            }
            out[n - 1] = out[n - 1] * R(inv_diag_[n - 1]);
            for (std::size_t i = n - 1; i-- > 0;) {
                out[i] = fma(-R(upper_[i]), out[i + 1], out[i]) * R(inv_diag_[i]);
            }
        }

        /// `out = A^-T rhs`. Same conventions as `solve`.
        template<Real R>
        void solve_transpose(std::span<const R> rhs, std::span<R> out) const {
            const std::size_t n = check(rhs.size(), out.size(), "vx::math::TridiagonalLu::solve_transpose");
            out[0] = rhs[0] * R(inv_diag_[0]);
            for (std::size_t i = 1; i < n; ++i) {
                out[i] = fma(-R(upper_[i - 1]), out[i - 1], rhs[i]) * R(inv_diag_[i]);
            }
            for (std::size_t i = n - 1; i-- > 0;) {
                out[i] = fma(-R(multiplier_[i]), out[i + 1], out[i]);
            }
        }

      private:
        [[nodiscard]] std::size_t check(std::size_t rhs, std::size_t out, const char* function) const {
            const std::size_t n = size();
            if (n == 0) {
                errors::throw_empty(function);
            }
            if (rhs != n) {
                errors::throw_size_mismatch(function, n, rhs);
            }
            if (out != n) {
                errors::throw_size_mismatch(function, n, out);
            }
            return n;
        }

        std::vector<double> multiplier_; ///< the multipliers of L, n - 1
        std::vector<double> upper_;      ///< the super-diagonal of U, n - 1
        std::vector<double> inv_diag_;   ///< the reciprocals of the pivots, n
    };

} // namespace math
VX_TARGET_END
