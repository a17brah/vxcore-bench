#pragma once

/// Dense symmetric matrices on `double`, for work done once per fit or per market rather than per path: LDL^T with
/// diagonal pivoting and the ridge chosen by generalised cross-validation (regressions), the cyclic Jacobi
/// eigen-decomposition, and the two repairs of a correlation matrix that is not positive definite (spectral clipping
/// and shrinkage toward the identity) with their adjoints. Row-major `double[n * n]` with both triangles supplied.
///
/// The arithmetic is Vector's (`vector/math/small_solver.hpp` and the second half of `vector/math/small_matrix.hpp`),
/// operation for operation, so the results are its bits; these functions branch on values (pivot choice, rotation
/// signs) and have no batch form. The only change is that no size is capped: Vector's fixed 64-row scratch is a
/// vector here when n is larger.

#include "vx/simd/real.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math {

    // ---- LDL^T and ridge -------------------------------------------------------------------------------------------

    /// What `ldlt_factor` found: the numerical rank and a condition proxy, `max |D_ii| / min |D_ii|` over the kept
    /// pivots (not a 2-norm condition number).
    struct LdltResult {
        bool success{false};       ///< every pivot is above the tolerance (full rank)
        std::size_t rank{};        ///< the number of pivots above the tolerance
        double min_pivot{0.0};     ///< the smallest kept |D_ii| (0 when the rank is 0)
        double max_pivot{0.0};     ///< the largest |D_ii|
        double cond_estimate{0.0}; ///< max_pivot / min_pivot, +inf when rank-deficient
    };

    namespace detail {
        inline void symmetric_swap(double* a, std::size_t n, std::size_t p, std::size_t q) noexcept {
            if (p == q) {
                return;
            }
            for (std::size_t k = 0; k < n; ++k) {
                std::swap(a[p * n + k], a[q * n + k]);
            }
            for (std::size_t k = 0; k < n; ++k) {
                std::swap(a[k * n + p], a[k * n + q]);
            }
        }
    } // namespace detail

    /// In-place `P^T A P = L D L^T` with diagonal pivoting (the largest remaining |diagonal| first): L in the strict
    /// lower triangle (unit diagonal implied), D on the diagonal, `perm[k]` the original index of row k. A pivot at or
    /// below `eps * max |diag A|` is rank deficiency: it is set to 0 and its column of L zeroed, so `ldlt_solve` drops
    /// that direction instead of dividing by it. Unlike Cholesky, the rank is reported rather than hidden.
    inline LdltResult ldlt_factor(double* a, std::size_t n, std::size_t* perm, double eps = 1e-13) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            perm[i] = i;
        }
        double maxdiag = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            maxdiag = std::max(maxdiag, std::abs(a[i * n + i]));
        }
        const double tol = eps * (maxdiag > 0.0 ? maxdiag : 1.0);

        LdltResult r;
        r.success = true;
        r.min_pivot = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < n; ++k) {
            std::size_t q = k;
            double best = std::abs(a[k * n + k]);
            for (std::size_t i = k + 1; i < n; ++i) {
                const double v = std::abs(a[i * n + i]);
                if (v > best) {
                    best = v;
                    q = i;
                }
            }
            if (q != k) {
                detail::symmetric_swap(a, n, k, q);
                std::swap(perm[k], perm[q]);
            }
            const double d = a[k * n + k];
            if (std::abs(d) <= tol) {
                r.success = false;
                a[k * n + k] = 0.0;
                for (std::size_t i = k + 1; i < n; ++i) {
                    a[i * n + k] = 0.0;
                }
                continue;
            }
            ++r.rank;
            r.max_pivot = std::max(r.max_pivot, std::abs(d));
            r.min_pivot = std::min(r.min_pivot, std::abs(d));
            const double inv = 1.0 / d;
            for (std::size_t i = k + 1; i < n; ++i) {
                a[i * n + k] *= inv;
            }
            for (std::size_t i = k + 1; i < n; ++i) {
                const double lik_d = a[i * n + k] * d;
                for (std::size_t j = k + 1; j <= i; ++j) {
                    const double upd = a[i * n + j] - lik_d * a[j * n + k];
                    a[i * n + j] = upd;
                    a[j * n + i] = upd;
                }
            }
        }
        if (r.rank == n && r.min_pivot > 0.0) {
            r.cond_estimate = r.max_pivot / r.min_pivot;
        } else {
            r.cond_estimate = std::numeric_limits<double>::infinity();
            if (r.rank == 0) {
                r.min_pivot = 0.0;
            }
        }
        return r;
    }

    /// Solves `A x = b` from the output of `ldlt_factor`: `x` holds b on entry and x on exit. A zero pivot contributes
    /// 0 (the minimum-norm solution in the pivoted basis).
    inline void ldlt_solve(const double* ld, std::size_t n, const std::size_t* perm, double* x) {
        constexpr std::size_t k_stack = 64;
        double stack[k_stack];
        std::vector<double> heap;
        double* t = stack;
        if (n > k_stack) {
            heap.resize(n);
            t = heap.data();
        }
        for (std::size_t k = 0; k < n; ++k) {
            t[k] = x[perm[k]];
        }
        for (std::size_t i = 0; i < n; ++i) {
            double s = t[i];
            for (std::size_t j = 0; j < i; ++j) {
                s -= ld[i * n + j] * t[j];
            }
            t[i] = s;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double d = ld[i * n + i];
            t[i] = (d != 0.0) ? t[i] / d : 0.0;
        }
        for (std::size_t i = n; i-- > 0;) {
            double s = t[i];
            for (std::size_t j = i + 1; j < n; ++j) {
                s -= ld[j * n + i] * t[j];
            }
            t[i] = s;
        }
        for (std::size_t k = 0; k < n; ++k) {
            x[perm[k]] = t[k];
        }
    }

    /// The ridge chosen by `select_ridge_gcv` and its scores.
    struct RidgeGcvResult {
        double ridge{0.0}; ///< the selected lambda
        double gcv{0.0};   ///< GCV(lambda), lower is better
        double dof{0.0};   ///< the effective degrees of freedom tr(H)
        double rss{0.0};   ///< the residual sum of squares
    };

    /// The ridge lambda of `grid` that minimises GCV(lambda) = N RSS / (N - dof)^2, computed from the Gram matrix:
    /// `G = X^T X` (m x m, not modified), `g = X^T y`, `yty = y^T y`, `N` samples. For each lambda, in grid order:
    /// factor `G + lambda I` (LDL^T), solve for beta, RSS = yty - 2 beta^T g + beta^T G beta, dof = tr((G + lambda
    /// I)^-1 G). Ties keep the earlier lambda; a lambda with N <= dof is skipped. When no lambda scores (or the grid or
    /// m is empty) the result is the first grid point with an infinite score.
    inline RidgeGcvResult select_ridge_gcv(const double* G, const double* g, double yty, std::size_t m, std::size_t N,
                                           std::span<const double> grid) {
        RidgeGcvResult best;
        best.gcv = std::numeric_limits<double>::infinity();
        if (grid.empty() || m == 0) {
            if (!grid.empty()) {
                best.ridge = grid.front();
            }
            return best;
        }
        std::vector<double> A(m * m), beta(m), col(m);
        std::vector<std::size_t> perm(m);
        for (const double lambda : grid) {
            for (std::size_t i = 0; i < m * m; ++i) {
                A[i] = G[i];
            }
            for (std::size_t i = 0; i < m; ++i) {
                A[i * m + i] += lambda;
            }
            ldlt_factor(A.data(), m, perm.data());
            for (std::size_t i = 0; i < m; ++i) {
                beta[i] = g[i];
            }
            ldlt_solve(A.data(), m, perm.data(), beta.data());
            double bg = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                bg += beta[i] * g[i];
            }
            double bgb = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                double gi = 0.0;
                for (std::size_t j = 0; j < m; ++j) {
                    gi += G[i * m + j] * beta[j];
                }
                bgb += beta[i] * gi;
            }
            const double rss = yty - 2.0 * bg + bgb;
            double dof = 0.0;
            for (std::size_t c = 0; c < m; ++c) {
                for (std::size_t i = 0; i < m; ++i) {
                    col[i] = G[i * m + c];
                }
                ldlt_solve(A.data(), m, perm.data(), col.data());
                dof += col[c];
            }
            const double denom = static_cast<double>(N) - dof;
            if (denom <= 0.0) {
                continue;
            }
            const double gcv = static_cast<double>(N) * rss / (denom * denom);
            if (gcv < best.gcv) {
                best.gcv = gcv;
                best.ridge = lambda;
                best.dof = dof;
                best.rss = rss;
            }
        }
        if (!(best.gcv < std::numeric_limits<double>::infinity())) {
            best.ridge = grid.front();
        }
        return best;
    }

    // ---- Eigen-decomposition and correlation repair ----------------------------------------------------------------

    /// The output of `sym_eigen_jacobi`: `lambda` ascending, and column k of the row-major `vectors` the unit
    /// eigenvector of `lambda[k]`, with its first non-zero entry positive.
    struct SymEigen {
        std::vector<double> lambda;
        std::vector<double> vectors;
        std::size_t sweeps{};
        bool converged{true};
    };

    /// The cap on Jacobi sweeps: n <= 32 converges in 10 or fewer, so this only bounds a pathological input.
    inline constexpr std::size_t k_jacobi_max_sweeps = 60;

    namespace detail {

        /// One Jacobi rotation zeroing `a[p][q]` (p < q): `a <- J^T a J`, `v <- v J` (Golub and Van Loan, section
        /// 8.4); t is the smaller root of t^2 + 2 theta t - 1 = 0.
        inline void jacobi_rotate(double* a, double* v, std::size_t n, std::size_t p, std::size_t q) noexcept {
            const double apq = a[p * n + q];
            if (apq == 0.0) {
                return;
            }
            const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
            const double sgn = (theta >= 0.0) ? 1.0 : -1.0;
            const double t = sgn / (abs(theta) + sqrt(fma(theta, theta, 1.0)));
            const double c = 1.0 / sqrt(fma(t, t, 1.0));
            const double s = t * c;
            const double tau = s / (1.0 + c);
            a[p * n + p] = fma(-t, apq, a[p * n + p]);
            a[q * n + q] = fma(t, apq, a[q * n + q]);
            a[p * n + q] = 0.0;
            a[q * n + p] = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                if (k == p || k == q) {
                    continue;
                }
                const double akp = a[k * n + p];
                const double akq = a[k * n + q];
                a[k * n + p] = fma(-s, fma(tau, akp, akq), akp);
                a[p * n + k] = a[k * n + p];
                a[k * n + q] = fma(s, fma(-tau, akq, akp), akq);
                a[q * n + k] = a[k * n + q];
            }
            for (std::size_t k = 0; k < n; ++k) {
                const double vkp = v[k * n + p];
                const double vkq = v[k * n + q];
                v[k * n + p] = fma(-s, fma(tau, vkp, vkq), vkp);
                v[k * n + q] = fma(s, fma(-tau, vkq, vkp), vkq);
            }
        }

        /// The Frobenius norm of the off-diagonal part.
        [[nodiscard]] inline double jacobi_off(const double* a, std::size_t n) noexcept {
            double s = 0.0;
            for (std::size_t p = 0; p + 1 < n; ++p) {
                for (std::size_t q = p + 1; q < n; ++q) {
                    s = fma(a[p * n + q], a[p * n + q], s);
                }
            }
            return sqrt(2.0 * s);
        }

        /// Ascending eigenvalues (ties keep their index order), the vectors permuted with them and each signed so that
        /// its first non-zero entry is positive.
        inline void sort_eigen_ascending(const std::vector<double>& a, const std::vector<double>& v, std::size_t n,
                                         SymEigen& out) {
            std::vector<std::size_t> idx(n);
            for (std::size_t i = 0; i < n; ++i) {
                idx[i] = i;
            }
            std::stable_sort(idx.begin(), idx.end(),
                             [&](std::size_t x, std::size_t y) { return a[x * n + x] < a[y * n + y]; });
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t src = idx[k];
                out.lambda[k] = a[src * n + src];
                double sign = 1.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (v[i * n + src] != 0.0) {
                        sign = (v[i * n + src] < 0.0) ? -1.0 : 1.0;
                        break;
                    }
                }
                for (std::size_t i = 0; i < n; ++i) {
                    out.vectors[i * n + k] = sign * v[i * n + src];
                }
            }
        }

        /// `Y = S^T X S`.
        inline void basis_forward(const double* S, std::size_t n, const double* X, double* Y) {
            std::vector<double> t(n * n, 0.0);
            for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t j = 0; j < n; ++j) {
                    double s = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        s += S[i * n + k] * X[i * n + j];
                    }
                    t[k * n + j] = s;
                }
            }
            for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t l = 0; l < n; ++l) {
                    double s = 0.0;
                    for (std::size_t j = 0; j < n; ++j) {
                        s += t[k * n + j] * S[j * n + l];
                    }
                    Y[k * n + l] = s;
                }
            }
        }

        /// `X = S Y S^T`.
        inline void basis_back(const double* S, std::size_t n, const double* Y, double* X) {
            std::vector<double> t(n * n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t l = 0; l < n; ++l) {
                    double s = 0.0;
                    for (std::size_t k = 0; k < n; ++k) {
                        s += S[i * n + k] * Y[k * n + l];
                    }
                    t[i * n + l] = s;
                }
            }
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    double s = 0.0;
                    for (std::size_t l = 0; l < n; ++l) {
                        s += t[i * n + l] * S[j * n + l];
                    }
                    X[i * n + j] = s;
                }
            }
        }

        inline void mirror_lower(double* m, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    m[i * n + j] = m[j * n + i];
                }
            }
        }

    } // namespace detail

    /// Cyclic Jacobi `A = S diag(lambda) S^T` of a symmetric A, to an off-diagonal norm of `1e-15 * ||A||_F`.
    /// `converged` is false when the sweep cap was hit first. The sweep order is fixed, so the result is the same on
    /// every run.
    [[nodiscard]] inline SymEigen sym_eigen_jacobi(const double* A, std::size_t n) {
        SymEigen out;
        out.lambda.assign(n, 0.0);
        out.vectors.assign(n * n, 0.0);
        if (n == 0) {
            return out;
        }
        std::vector<double> a(A, A + n * n);
        std::vector<double> v(n * n, 0.0);
        double norm = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            v[i * n + i] = 1.0;
            for (std::size_t j = 0; j < n; ++j) {
                norm += a[i * n + j] * a[i * n + j];
            }
        }
        const double tol = 1e-15 * max(sqrt(norm), 1e-300);
        out.converged = false;
        for (std::size_t sweep = 0; sweep < k_jacobi_max_sweeps; ++sweep) {
            if (detail::jacobi_off(a.data(), n) <= tol) {
                out.converged = true;
                break;
            }
            for (std::size_t p = 0; p + 1 < n; ++p) {
                for (std::size_t q = p + 1; q < n; ++q) {
                    detail::jacobi_rotate(a.data(), v.data(), n, p, q);
                }
            }
            out.sweeps = sweep + 1;
        }
        if (!out.converged) {
            out.converged = detail::jacobi_off(a.data(), n) <= tol;
        }
        detail::sort_eigen_ascending(a, v, n, out);
        return out;
    }

    /// The Loewner matrix of divided differences of the clip `phi(l) = max(l, eps)`, in [0, 1] and exactly symmetric:
    ///     G_ij = (phi(l_i) - phi(l_j)) / (l_i - l_j),  G_ii = 1 if l_i > eps else 0 (also the limit when l_i == l_j)
    [[nodiscard]] inline std::vector<double> loewner_gamma(const std::vector<double>& lambda, double eps) {
        const std::size_t n = lambda.size();
        std::vector<double> g(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                const double li = lambda[i];
                const double lj = lambda[j];
                if (i == j || li == lj) {
                    g[i * n + j] = (li > eps) ? 1.0 : 0.0;
                    continue;
                }
                g[i * n + j] = (max(li, eps) - max(lj, eps)) / (li - lj);
            }
        }
        return g;
    }

    /// A correlation matrix repaired by spectral clipping, with the eigen-decomposition kept for the adjoint.
    struct SpectralRepair {
        std::vector<double> rho_bar; ///< n * n, symmetric, unit diagonal
        std::vector<double> lambda;  ///< the eigenvalues of the input, ascending
        std::vector<double> vectors; ///< S, column k the eigenvector of lambda[k]
        std::vector<double> c_diag;  ///< diag(S max(Lambda, eps) S^T)
        std::size_t n_clipped{0};
        double lambda_min_in{0.0};
        /// The smallest eigenvalue of `rho_bar`, measured: the renormalisation of the rows lowers it below eps, to
        /// about `eps / max_i C_ii`.
        double lambda_min_out{0.0};
        bool active{false}; ///< false: no eigenvalue was below eps and `rho_bar` is the input, bit for bit
        bool converged{true};
    };

    /// Spectral clipping with the rows renormalised (Jaeckel, "Monte Carlo methods in finance", section 6.2):
    /// `C = S max(Lambda, eps) S^T`, `rho_bar = D^-1/2 C D^-1/2` with D = diag(C); positive definite with a unit
    /// diagonal. To correlate draws, use the Cholesky factor of `rho_bar`, not `D^-1/2 S sqrt(max(Lambda, eps))`, which
    /// depends on the sign and order the eigen-solver gives its vectors.
    [[nodiscard]] inline SpectralRepair spectral_repair(const double* rho, std::size_t n, double eps) {
        SpectralRepair r;
        const SymEigen e = sym_eigen_jacobi(rho, n);
        r.lambda = e.lambda;
        r.vectors = e.vectors;
        r.converged = e.converged;
        r.lambda_min_in = n ? e.lambda.front() : 0.0;
        for (const double l : e.lambda) {
            if (l < eps) {
                ++r.n_clipped;
            }
        }
        r.active = r.n_clipped > 0;
        r.c_diag.assign(n, 1.0);
        if (!r.active) {
            r.rho_bar.assign(rho, rho + n * n);
            r.lambda_min_out = r.lambda_min_in;
            return r;
        }
        std::vector<double> C(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    s += r.vectors[i * n + k] * r.vectors[j * n + k] * max(e.lambda[k], eps);
                }
                C[i * n + j] = s;
            }
        }
        detail::mirror_lower(C.data(), n);
        for (std::size_t i = 0; i < n; ++i) {
            r.c_diag[i] = C[i * n + i];
        }
        r.rho_bar.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            r.rho_bar[i * n + i] = 1.0;
            for (std::size_t j = 0; j < i; ++j) {
                r.rho_bar[i * n + j] = C[i * n + j] / sqrt(r.c_diag[i] * r.c_diag[j]);
            }
        }
        detail::mirror_lower(r.rho_bar.data(), n);
        r.lambda_min_out = sym_eigen_jacobi(r.rho_bar.data(), n).lambda.front();
        return r;
    }

    /// A correlation matrix repaired by shrinkage toward the identity, with its smallest eigenpair kept for the
    /// adjoint.
    struct ShrinkRepair {
        std::vector<double> rho_bar; ///< a rho + (1 - a) I
        std::vector<double> s_min;   ///< the eigenvector of the smallest eigenvalue of the input
        double a{1.0};
        double lambda_min_in{0.0};
        double lambda_min_out{0.0};
        /// `lambda_1 - lambda_0`: a repeated smallest eigenvalue (gap 0) makes the adjoint ambiguous.
        double gap{0.0};
        bool active{false}; ///< false: the smallest eigenvalue was at least eps and `rho_bar` is the input
        bool converged{true};
    };

    /// `a = (1 - eps) / (1 - lambda_min)`, `rho_bar = a rho + (1 - a) I`: the smallest eigenvalue lands on eps and the
    /// diagonal stays exactly 1.
    [[nodiscard]] inline ShrinkRepair shrink_repair(const double* rho, std::size_t n, double eps) {
        ShrinkRepair r;
        const SymEigen e = sym_eigen_jacobi(rho, n);
        r.converged = e.converged;
        r.lambda_min_in = n ? e.lambda.front() : 0.0;
        r.gap = (n > 1) ? (e.lambda[1] - e.lambda[0]) : 1.0;
        r.s_min.assign(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            r.s_min[i] = e.vectors[i * n];
        }
        r.active = r.lambda_min_in < eps;
        if (!r.active) {
            r.rho_bar.assign(rho, rho + n * n);
            r.lambda_min_out = r.lambda_min_in;
            return r;
        }
        r.a = (1.0 - eps) / (1.0 - r.lambda_min_in);
        r.rho_bar.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            r.rho_bar[i * n + i] = 1.0;
            for (std::size_t j = 0; j < i; ++j) {
                r.rho_bar[i * n + j] = r.a * rho[i * n + j];
            }
        }
        detail::mirror_lower(r.rho_bar.data(), n);
        r.lambda_min_out = sym_eigen_jacobi(r.rho_bar.data(), n).lambda.front();
        return r;
    }

    /// The reverse of `shrink_repair`: the adjoint of its input from the adjoint `rho_bar_bar` of its output. The
    /// second term is the sensitivity of the shrink factor through the smallest eigenvalue (Hellmann-Feynman; valid
    /// for a simple smallest eigenvalue, see `ShrinkRepair::gap`):
    ///     out = a rho_bar_bar + <rho_bar_bar, rho - I> a' s_min s_min^T,  a' = a / (1 - lambda_min)
    /// `out` must not alias `rho_bar_bar`.
    inline void shrink_repair_adjoint(const ShrinkRepair& r, const double* rho, std::size_t n,
                                      const double* rho_bar_bar, double* out) {
        if (!r.active) {
            for (std::size_t c = 0; c < n * n; ++c) {
                out[c] = rho_bar_bar[c];
            }
            return;
        }
        double ip = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                ip += rho_bar_bar[i * n + j] * (rho[i * n + j] - ((i == j) ? 1.0 : 0.0));
            }
        }
        const double w = ip * (r.a / (1.0 - r.lambda_min_in));
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                out[i * n + j] = r.a * rho_bar_bar[i * n + j] + w * r.s_min[i] * r.s_min[j];
            }
        }
    }

    /// The reverse of `spectral_repair`, in two stages, symmetrised on exit like `cholesky_adjoint`:
    ///   1. the row normalisation: Cbar_ij = rho_bar_bar_ij / sqrt(C_ii C_jj),
    ///      Cbar_kk = -(1 / C_kk) sum_{j != k} rho_bar_bar_kj rho_bar_kj;
    ///   2. Daleckii-Krein: out = S [Gamma o (S^T Cbar S)] S^T, Gamma = loewner_gamma(lambda, eps).
    /// `out` must not alias `rho_bar_bar`.
    inline void spectral_repair_adjoint(const SpectralRepair& r, std::size_t n, const double* rho_bar_bar, double eps,
                                        double* out) {
        if (!r.active) {
            for (std::size_t c = 0; c < n * n; ++c) {
                out[c] = rho_bar_bar[c];
            }
            return;
        }
        std::vector<double> cbar(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double d = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j) {
                    continue;
                }
                d += rho_bar_bar[i * n + j] * r.rho_bar[i * n + j];
                cbar[i * n + j] = rho_bar_bar[i * n + j] / sqrt(r.c_diag[i] * r.c_diag[j]);
            }
            cbar[i * n + i] = -d / r.c_diag[i];
        }
        const std::vector<double> gamma = loewner_gamma(r.lambda, eps);
        std::vector<double> m(n * n, 0.0);
        detail::basis_forward(r.vectors.data(), n, cbar.data(), m.data());
        for (std::size_t c = 0; c < n * n; ++c) {
            m[c] *= gamma[c];
        }
        detail::basis_back(r.vectors.data(), n, m.data(), out);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const double s = (out[i * n + j] + out[j * n + i]) * 0.5;
                out[i * n + j] = s;
                out[j * n + i] = s;
            }
        }
    }

} // namespace math
VX_TARGET_END
