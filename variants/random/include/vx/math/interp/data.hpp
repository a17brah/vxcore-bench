#pragma once

/// The plain data of an interpolation curve: numbers and pointers, nothing else. A curve (<vx/math/interp.hpp>) hands
/// these to a kernel, whose per-target body rebuilds the evaluating `CurveView` from them (`vx::array::interpolate`).
///
/// This header is the one part of the interpolation code that is target independent, so it lives in its own namespace,
/// `vx::interpolation`, and holds no function: everything that evaluates or fits is in the target namespace
/// (`vx::math::interp`). The pointers point into the curve that made the data, which must outlive it and not change.

#include <cstddef>

namespace vx::interpolation {

    enum class AxisKind : int { uniform = 0, sorted = 1 };

    /// An axis: where the knots are, and what a query on a knot belongs to. Only the fields of `kind` are used.
    struct AxisData {
        AxisKind kind = AxisKind::uniform;
        std::size_t n = 0; ///< the number of knots
        // Uniform: knot i is `x0 + i * dx`. `lo` and `hi` clamp the scaled coordinate `u = (x - x0) / dx`, `sign` and
        // `bias` turn its floor into the cell number for the tie rule (see `UniformAxis`).
        double x0 = 0.0;
        double dx = 1.0;
        double inv_dx = 1.0;
        double lo = -1.0;
        double hi = 0.0;
        double sign = 1.0;
        double bias = 1.0;
        // Sorted: `search` holds the knots (or their successors, for the left tie) padded with +inf to a power of two
        // `padded` that exceeds n; `origin` and `inv_h` hold, for each of the n + 1 cells, the knot its local
        // coordinate starts at and the reciprocal of the width that scales it.
        const double* search = nullptr;
        const double* origin = nullptr;
        const double* inv_h = nullptr;
        std::size_t padded = 0;
    };

    /// A curve: its axis and the n + 1 coefficients of each power of the local coordinate (`coef[j][k]`, `j <=
    /// degree`).
    struct CurveData {
        AxisData axis;
        int degree = 1;
        const double* coef[4] = {};
    };

} // namespace vx::interpolation
