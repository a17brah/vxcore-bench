#pragma once

/// Small dense symmetric positive definite linear algebra on a `double` or a batch (`vx::Real`): with a batch, every
/// lane holds its own matrix (lane l of element (i, j) is entry (i, j) of matrix l), so W matrices are factored at
/// once. Matrices are row-major `R[n * n]`; the factor is written in place in the lower triangle and the strict upper
/// triangle is left as it was.
///
/// Every function here is made of exact operations (`+`, `-`, `*`, `/`, `sqrt`, `fma`, `max`, `select`), each rounded
/// on its own, so a lane of a batch gives the bits of the `double` call on its matrix, on every width and target
/// (tests/vx/linalg_checks.cpp), and the `double` call gives the bits of Vector's `vector/math/small_matrix.hpp`. The
/// products that feed a sum are written as `fma` where Vector fuses them and round twice where Vector does; this
/// relies on the per-target `-ffp-contract=off` (a file that includes this header with contraction on may fuse more).
///
/// The functions are meant for small n (factors of correlation matrices, Gram matrices of a regression): O(n^3) work,
/// no blocking, no allocation.

#include "vx/simd/batch.hpp"
#include "vx/simd/real.hpp"

#include <cstddef>

VX_TARGET_BEGIN
namespace math {

    namespace detail {

        /// `A[i][j] - sum_{k<j} L[i][k] L[j][k]` on the factor being built in place: the one Cholesky update, one `fma`
        /// per term.
        template<Real R>
        [[nodiscard]] VX_INLINE R cholesky_residual(const R* a, std::size_t n, std::size_t i, std::size_t j) noexcept {
            R s = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k) {
                s = fma(-a[i * n + k], a[j * n + k], s);
            }
            return s;
        }

        /// `num / den` where `den > 0`, and 0 elsewhere: a column whose pivot was floored to zero contributes nothing.
        template<Real R>
        [[nodiscard]] VX_INLINE R divide_by_pivot(const R& num, const R& den) noexcept {
            return select(den > R(0.0), num / max(den, R(1e-300)), R(0.0));
        }

    } // namespace detail

    /// In-place lower Cholesky factor `A = L L^T` that never fails: a pivot `A[i][i] - sum_k L[i][k]^2` below zero is
    /// taken as zero, and a column whose pivot is zero (or below `eps`, where dividing would blow the later rows up to
    /// about 1e150) is set to zero. The factor is then finite and bounded by `sqrt(diag A)`, and `L L^T` is the nearest
    /// matrix this elimination can reach; on a positive definite input it is the ordinary factor. Use
    /// `cholesky_strict` to be told when the input is not positive definite.
    template<Real R>
    void cholesky_floored(R* a, std::size_t n, double eps = 1e-300) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                const R s = detail::cholesky_residual(a, n, i, j);
                const R d = a[j * n + j];
                a[i * n + j] = select(d > R(0.0), s / max(d, R(eps)), R(0.0));
            }
            a[i * n + i] = sqrt(max(detail::cholesky_residual(a, n, i, i), R(0.0)));
        }
    }

    /// In-place lower Cholesky factor that refuses: returns false as soon as a pivot `A[i][i] - sum_k L[i][k]^2` is not
    /// above `rel_pivot * max_i A[i][i]` (the factor is then partial and must not be used). The threshold is relative,
    /// so the decision does not depend on the scale of the matrix. On a positive definite input the factor is the bits
    /// of `cholesky_floored`. A NaN pivot refuses.
    [[nodiscard]] inline bool cholesky_strict(double* a, std::size_t n, double rel_pivot = 1e-14) noexcept {
        double max_diag = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (a[i * n + i] > max_diag) {
                max_diag = a[i * n + i];
            }
        }
        const double min_pivot = rel_pivot * max_diag;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                a[i * n + j] = detail::cholesky_residual(a, n, i, j) / a[j * n + j];
            }
            const double s = detail::cholesky_residual(a, n, i, i);
            if (!(s > min_pivot)) {
                return false;
            }
            a[i * n + i] = sqrt(s);
        }
        return true;
    }

    /// Solves `A x = b` from the lower factor `L` of A: `x` holds b on entry and x on exit. A column with a zero pivot
    /// (a floored factor of a singular matrix) contributes 0, so x is finite.
    template<Real R>
    void cholesky_solve(const R* L, std::size_t n, R* x) noexcept {
        for (std::size_t i = 0; i < n; ++i) { // L y = b
            R s = x[i];
            for (std::size_t j = 0; j < i; ++j) {
                s = fma(-L[i * n + j], x[j], s);
            }
            x[i] = detail::divide_by_pivot(s, L[i * n + i]);
        }
        for (std::size_t i = n; i-- > 0;) { // L^T x = y
            R s = x[i];
            for (std::size_t j = i + 1; j < n; ++j) {
                s = fma(-L[j * n + i], x[j], s);
            }
            x[i] = detail::divide_by_pivot(s, L[i * n + i]);
        }
    }

    /// `cholesky_floored(a, n, eps)`, then `cholesky_solve`: `a` is overwritten with the factor, `x` holds b on entry.
    template<Real R>
    void spd_solve(R* a, std::size_t n, R* x, double eps = 1e-300) noexcept {
        cholesky_floored(a, n, eps);
        cholesky_solve(a, n, x);
    }

    /// `out = L z` for the lower factor L (correlates independent normals). `out` must not alias `z`.
    template<Real R>
    void matvec_lower(const R* L, std::size_t n, const R* z, R* out) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            R s(0.0);
            for (std::size_t k = 0; k <= i; ++k) {
                s = s + L[i * n + k] * z[k];
            }
            out[i] = s;
        }
    }

    /// Solves `X L^T = M` on lower triangles (`X = M L^-T`, both lower triangular): only the lower triangle of `M` is
    /// read and only that of `X` written. `X` may alias `M`. A column with a zero pivot contributes 0.
    ///     X[a][b] = (M[a][b] - sum_{c<b} X[a][c] L[b][c]) / L[b][b]
    template<Real R>
    void rsolve_lower_transpose(const R* L, std::size_t n, const R* M, R* X) noexcept {
        for (std::size_t a = 0; a < n; ++a) {
            for (std::size_t b = 0; b <= a; ++b) {
                R s = M[a * n + b];
                for (std::size_t c = 0; c < b; ++c) {
                    s = s - X[a * n + c] * L[b * n + c];
                }
                X[a * n + b] = detail::divide_by_pivot(s, L[b * n + b]);
            }
        }
    }

    /// The reverse (adjoint) of the Cholesky factorisation (Murray 2016, "Differentiation of the Cholesky
    /// decomposition", eq. 8): given the factor `L` and the adjoint `Lbar` of a function of L (lower triangular),
    /// writes the adjoint of the input matrix,
    ///     rho_bar = sym(L^-T Phi(L^T Lbar) L^-1),  Phi = the lower triangle with its diagonal halved,
    /// symmetrised so that both (i, j) and (j, i) are free entries: `sum_ij rho_bar[i][j] dA[i][j]` is the first-order
    /// change of the function. Zero pivots contribute 0. `rho_bar` must not alias `L` or `Lbar`.
    template<Real R>
    void cholesky_adjoint(const R* L, std::size_t n, const R* Lbar, R* rho_bar) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                if (j > i) {
                    rho_bar[i * n + j] = R(0.0);
                    continue;
                }
                R s(0.0);
                for (std::size_t k = i; k < n; ++k) {
                    s = s + L[k * n + i] * Lbar[k * n + j];
                }
                rho_bar[i * n + j] = (i == j) ? s * R(0.5) : s;
            }
        }
        for (std::size_t i = n; i-- > 0;) {
            for (std::size_t j = 0; j < n; ++j) {
                R s = rho_bar[i * n + j];
                for (std::size_t k = i + 1; k < n; ++k) {
                    s = s - L[k * n + i] * rho_bar[k * n + j];
                }
                rho_bar[i * n + j] = detail::divide_by_pivot(s, L[i * n + i]);
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = n; j-- > 0;) {
                R s = rho_bar[i * n + j];
                for (std::size_t k = j + 1; k < n; ++k) {
                    s = s - rho_bar[i * n + k] * L[k * n + j];
                }
                rho_bar[i * n + j] = detail::divide_by_pivot(s, L[j * n + j]);
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const R m = (rho_bar[i * n + j] + rho_bar[j * n + i]) * R(0.5);
                rho_bar[i * n + j] = m;
                rho_bar[j * n + i] = m;
            }
        }
    }

} // namespace math
VX_TARGET_END
