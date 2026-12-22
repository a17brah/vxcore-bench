#pragma once

/// A piecewise polynomial of degree 0, 1 or 3 on an axis (<vx/math/interp/axis.hpp>), evaluated on a `double` or a
/// batch.
///
/// A curve over n knots has n + 1 cells (the two tails and the n - 1 cells between knots), each holding its polynomial
/// in the cell's local coordinate: `p(t) = c0 + t (c1 + t (c2 + t c3))`, one Horner chain of explicit `fma`. A query
/// is: locate the cell, gather its Degree + 1 coefficients, evaluate. Nothing else: **extrapolation is data, not
/// code.** A tail is a cell with its own polynomial (`Extrap::flat`: the end value; `linear`: the end value and the end
/// slope; `extend`: the end cell's polynomial continued), each side its own, and the evaluation has no tail branch.
///
/// Every function here is generic over `vx::Real`: on a batch, lane l gives the bits of the `double` call on lane l's
/// query, for the value, the slope, the second derivative and the adjoint (tests/vx/interp_checks.cpp). Exact
/// operations only (`+ - *`, `fma`, `floor`, compare, gather).
///
/// The derivative in x is the derivative of the piecewise polynomial the value comes from (`p'(t) * inv_h`), not a
/// finite difference; on a knot, the cell the tie rule chooses decides which side's slope is reported. A NaN query
/// gives NaN in every output. A degree 0 curve has slope and curvature 0 (there is no Dirac).
///
/// The adjoint in the data has two stages (docs/interpolation_design.md section 2). Stage 1 is here: `adjoint(x, fbar,
/// acc)` adds `fbar * t^j` to the adjoint of coefficient j of the query's cell, O(1) and without allocation
/// (`NodeAdjoint` holds one cell's Degree + 1 numbers per cell). On a batch the lanes are added one after the other,
/// lane 0 first, so that the buffer has the same bits on every width when the batches go in query order. Stage 2, once
/// after the sweep, maps the coefficient adjoints to the adjoints of the data: `Fit::adjoint`
/// (<vx/math/interp/fit.hpp>).
///
/// `CurveView` is the non-owning, trivially copyable form (an `AxisData` and Degree + 1 pointers); `Curve` owns the
/// coefficients and the axis. To pass a curve to a kernel, pass `curve.data()` (target independent) and rebuild the
/// view in the kernel body, which is what `vx::array::interpolate` does.

#include "vx/base/error.hpp"
#include "vx/math/interp/axis.hpp"
#include "vx/math/interp/data.hpp"
#include "vx/math/root.hpp"
#include "vx/simd/batch.hpp"
#include "vx/simd/real.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

VX_TARGET_BEGIN
namespace math::interp {

    /// What a tail evaluates beyond the end knot.
    enum class Extrap {
        flat,   ///< the end value, constant
        linear, ///< the end value and the end slope (the secant of the end cell for a linear fit, the knot slope for
                ///< Hermite)
        extend  ///< the polynomial of the end cell, continued
    };

    /// The extrapolation of each side.
    struct Tails {
        Extrap left = Extrap::flat;
        Extrap right = Extrap::flat;
    };

    /// The adjoints of the coefficients of a curve's cells, the buffer of stage 1: `(n + 1) * (degree + 1)` numbers,
    /// cell by cell (`values()[k * stride + j]` is the adjoint of coefficient j of cell k).
    class NodeAdjoint {
      public:
        NodeAdjoint() = default;
        /// A zeroed buffer for `cells` cells of a curve of degree `degree`.
        NodeAdjoint(std::size_t cells, int degree)
            : stride_(static_cast<std::size_t>(degree) + 1), v_(cells * stride_, 0.0) {}

        [[nodiscard]] std::size_t stride() const noexcept { return stride_; }
        [[nodiscard]] std::size_t cells() const noexcept { return stride_ == 0 ? 0 : v_.size() / stride_; }
        [[nodiscard]] double* data() noexcept { return v_.data(); }
        [[nodiscard]] const double* data() const noexcept { return v_.data(); }
        [[nodiscard]] std::span<double> values() noexcept { return v_; }
        [[nodiscard]] std::span<const double> values() const noexcept { return v_; }
        [[nodiscard]] double& operator()(std::size_t cell, int coefficient) noexcept {
            return v_[cell * stride_ + static_cast<std::size_t>(coefficient)];
        }
        [[nodiscard]] double operator()(std::size_t cell, int coefficient) const noexcept {
            return v_[cell * stride_ + static_cast<std::size_t>(coefficient)];
        }
        void clear() noexcept { v_.assign(v_.size(), 0.0); }

      private:
        std::size_t stride_ = 0;
        std::vector<double> v_;
    };

    namespace detail {

        VX_INLINE void store_lanes(double v, double* p) noexcept { p[0] = v; }
        template<class Abi>
        VX_INLINE void store_lanes(const Batch<double, Abi>& v, double* p) noexcept {
            v.store(p);
        }
        VX_INLINE void store_lanes(std::int64_t v, std::int64_t* p) noexcept { p[0] = v; }
        template<class Abi>
        VX_INLINE void store_lanes(const Batch<std::int64_t, Abi>& v, std::int64_t* p) noexcept {
            v.store(p);
        }

        /// `cbar[k_l * S + j] += g[j][l]` for the lanes l = 0, 1, ... in that order.
        template<Real R, std::size_t S>
        VX_INLINE void scatter(const IndexOf<R>& k, const R (&g)[S], double* cbar) noexcept {
            constexpr std::size_t W = lanes_of<R>;
            std::int64_t kk[W];
            double gg[S][W];
            store_lanes(k, kk);
            for (std::size_t j = 0; j < S; ++j) {
                store_lanes(g[j], gg[j]);
            }
            for (std::size_t l = 0; l < W; ++l) {
                double* p = cbar + static_cast<std::size_t>(kk[l]) * S;
                for (std::size_t j = 0; j < S; ++j) {
                    p[j] += gg[j][l];
                }
            }
        }

    } // namespace detail

    template<Axis A, int Degree>
    class Curve;

    /// A curve that borrows its coefficients: pointers and a few numbers, trivially copyable. Valid while the curve
    /// (or the buffers) it was made from lives and is not modified.
    template<Axis A, int Degree>
        requires(Degree == 0 || Degree == 1 || Degree == 3)
    class CurveView {
      public:
        using axis_type = A;
        static constexpr int degree = Degree;
        static constexpr std::size_t stride = static_cast<std::size_t>(Degree) + 1;

        CurveView() = default;
        CurveView(const interpolation::AxisData& axis, const double* const* coef) noexcept : axis_(axis) {
            for (std::size_t j = 0; j < stride; ++j) {
                coef_[j] = coef[j];
            }
        }
        /// From the plain data of a curve of this axis and degree (checked in debug builds only).
        explicit CurveView(const interpolation::CurveData& d) noexcept : axis_(d.axis) {
            assert(d.degree == Degree && d.axis.kind == A::kind);
            for (std::size_t j = 0; j < stride; ++j) {
                coef_[j] = d.coef[j];
            }
        }

        [[nodiscard]] interpolation::CurveData data() const noexcept {
            interpolation::CurveData d;
            d.axis = axis_;
            d.degree = Degree;
            for (std::size_t j = 0; j < stride; ++j) {
                d.coef[j] = coef_[j];
            }
            return d;
        }

        /// The number of knots.
        [[nodiscard]] std::size_t size() const noexcept { return axis_.n; }

        template<Real R>
        [[nodiscard]] VX_INLINE Cell<R> locate(R x) const noexcept {
            return A::locate_in(axis_, x);
        }

        /// The curve at `x`.
        template<Real R>
        [[nodiscard]] VX_INLINE R operator()(R x) const noexcept {
            const Cell<R> c = locate(x);
            const R c0 = detail::gather_at(coef_[0], c.k);
            if constexpr (Degree == 0) {
                return fma(c.t, R(0.0), c0); // the NaN of a NaN query, c0 otherwise
            } else {
                const R c1 = detail::gather_at(coef_[1], c.k);
                if constexpr (Degree == 1) {
                    return fma(c.t, c1, c0);
                } else {
                    const R c2 = detail::gather_at(coef_[2], c.k);
                    const R c3 = detail::gather_at(coef_[3], c.k);
                    return fma(c.t, fma(c.t, fma(c.t, c3, c2), c1), c0);
                }
            }
        }

        /// The curve and its slope d/dx at `x`: the value and the derivative of the polynomial of the query's cell.
        template<Real R>
        [[nodiscard]] VX_INLINE Jet<R> value_and_slope(R x) const noexcept {
            const Cell<R> c = locate(x);
            const R t = c.t;
            const R c0 = detail::gather_at(coef_[0], c.k);
            if constexpr (Degree == 0) {
                return {fma(t, R(0.0), c0), fma(t, R(0.0), R(0.0)) * c.inv_h};
            } else {
                const R c1 = detail::gather_at(coef_[1], c.k);
                if constexpr (Degree == 1) {
                    return {fma(t, c1, c0), fma(t, R(0.0), c1) * c.inv_h};
                } else {
                    const R c2 = detail::gather_at(coef_[2], c.k);
                    const R c3 = detail::gather_at(coef_[3], c.k);
                    // Horner's intermediates h2, h1 give the derivative: p' = h1 + t (h2 + t c3).
                    const R h2 = fma(t, c3, c2);
                    const R h1 = fma(t, h2, c1);
                    return {fma(t, h1, c0), fma(t, fma(t, c3, h2), h1) * c.inv_h};
                }
            }
        }

        /// d^2/dx^2 at `x`: `p''(t) * inv_h^2`; zero for degree 0 and 1 (NaN for a NaN query).
        template<Real R>
        [[nodiscard]] VX_INLINE R second_derivative(R x) const noexcept {
            const Cell<R> c = locate(x);
            R p2 = fma(c.t, R(0.0), R(0.0));
            if constexpr (Degree == 3) {
                const R c2 = detail::gather_at(coef_[2], c.k);
                const R c3 = detail::gather_at(coef_[3], c.k);
                // 2 c2 + 6 c3 t, with 6 c3 formed first: a flat tail at t = DBL_MAX gives 0, where 6 t would be inf
                // and inf * 0 NaN.
                p2 = fma(c.t, c3 * R(6.0), c2 + c2);
            }
            return p2 * c.inv_h * c.inv_h;
        }

        /// Stage 1 of the adjoint, into the raw buffer of `NodeAdjoint::data()`: adds `fbar * t^j` to the adjoint of
        /// coefficient j of the query's cell, for each lane in turn, lane 0 first. A NaN query adds NaN to cell 0 (as
        /// its value is NaN).
        template<Real R>
        VX_INLINE void adjoint(R x, R fbar, double* cbar) const noexcept {
            const Cell<R> c = locate(x);
            R g[stride];
            g[0] = fma(c.t, R(0.0), fbar);
            if constexpr (Degree >= 1) {
                g[1] = fbar * c.t;
            }
            if constexpr (Degree == 3) {
                const R t2 = c.t * c.t;
                g[2] = fbar * t2;
                g[3] = fbar * (t2 * c.t);
            }
            detail::scatter<R, stride>(c.k, g, cbar);
        }

        /// Stage 1 into a `NodeAdjoint` made for this curve (`cells() == size() + 1`, `stride() == degree + 1`).
        template<Real R>
        VX_INLINE void adjoint(R x, R fbar, NodeAdjoint& acc) const noexcept {
            assert(acc.stride() == stride && acc.cells() == axis_.n + 1);
            adjoint(x, fbar, acc.data());
        }

      private:
        interpolation::AxisData axis_{};
        const double* coef_[stride] = {};
    };

    /// A curve that owns its axis and its coefficients. `coefficients` is block by block: first the n + 1 values of
    /// c0, then those of c1, ... (`Degree + 1` blocks). Use the fits (<vx/math/interp/fit.hpp>) to make one from data.
    /// Evaluating through `Curve` builds a `CurveView` per call; in a loop, take `view()` once.
    template<Axis A, int Degree>
    class Curve {
      public:
        using axis_type = A;
        using view_type = CurveView<A, Degree>;
        static constexpr int degree = Degree;

        /// Throws `array.size_mismatch` unless there are `(n + 1) * (Degree + 1)` coefficients.
        Curve(A axis, std::vector<double> coefficients) : axis_(std::move(axis)), coef_(std::move(coefficients)) {
            const std::size_t want = (axis_.size() + 1) * (static_cast<std::size_t>(Degree) + 1);
            if (coef_.size() != want) {
                errors::throw_size_mismatch("vx::math::interp::Curve", want, coef_.size());
            }
        }

        [[nodiscard]] const A& axis() const noexcept { return axis_; }
        /// The number of knots.
        [[nodiscard]] std::size_t size() const noexcept { return axis_.size(); }
        /// The number of cells, n + 1.
        [[nodiscard]] std::size_t cells() const noexcept { return axis_.size() + 1; }
        /// Coefficient j of cell k.
        [[nodiscard]] double coefficient(int j, std::size_t k) const noexcept {
            return coef_[static_cast<std::size_t>(j) * cells() + k];
        }
        [[nodiscard]] std::span<const double> coefficients() const noexcept { return coef_; }

        [[nodiscard]] view_type view() const noexcept {
            const double* p[view_type::stride];
            for (std::size_t j = 0; j < view_type::stride; ++j) {
                p[j] = coef_.data() + j * cells();
            }
            return view_type(axis_.data(), p);
        }
        /// The plain data of the curve, for a kernel.
        [[nodiscard]] interpolation::CurveData data() const noexcept { return view().data(); }

        template<Real R>
        [[nodiscard]] R operator()(R x) const noexcept {
            return view()(x);
        }
        template<Real R>
        [[nodiscard]] Jet<R> value_and_slope(R x) const noexcept {
            return view().value_and_slope(x);
        }
        template<Real R>
        [[nodiscard]] R second_derivative(R x) const noexcept {
            return view().second_derivative(x);
        }
        template<Real R>
        void adjoint(R x, R fbar, NodeAdjoint& acc) const noexcept {
            view().adjoint(x, fbar, acc);
        }

        /// A zeroed buffer for this curve's stage 1.
        [[nodiscard]] NodeAdjoint make_adjoint() const { return NodeAdjoint(cells(), Degree); }

      private:
        A axis_;
        std::vector<double> coef_;
    };

} // namespace math::interp
VX_TARGET_END
