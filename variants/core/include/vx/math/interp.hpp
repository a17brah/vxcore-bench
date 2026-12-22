#pragma once

/// One-dimensional interpolation and extrapolation: axes, piecewise polynomial curves of degree 0, 1 and 3 on a
/// `double` or a batch, their fits and their derivatives (value, slope, second derivative, the two-stage adjoint and
/// the tangent in the data). Design and reasons: docs/interpolation_design.md.
///
///     using namespace vx::math::interp;
///     const UniformAxis axis(0.0, 0.25, 9);                            // or SortedAxis(knots)
///     const auto fit = fit_linear(axis, y, {.left = Extrap::flat, .right = Extrap::linear});
///     double f = fit(0.7);                                             // or a vx::Batch<double>
///     auto [value, slope] = fit.value_and_slope(0.7);
///     vx::array::interpolate(fit.curve(), queries, out);               // a span, at the best width the CPU has
///
///     NodeAdjoint acc = fit.make_adjoint();                            // the reverse sweep
///     for (...) fit.curve().adjoint(x, fbar, acc);                     // stage 1 per query
///     fit.adjoint(acc, ybar);                                          // stage 2, once
///
///     const auto spline = fit_cubic(axis, y, NaturalSpline{}, {Extrap::linear, Extrap::linear});
///     const auto mono = fit_cubic(axis, y, Pchip{});                   // or Hyman<>{}, Akima{}, ...
///     spline.adjoint(acc, ybar);                                       // through the slopes, with the exact J
///     const auto smooth = fit_least_squares(axis, xs, ys, 1e-3);       // observations (xs, ys), a roughness
///
/// Every fit (`LinearFit`, `StepFit`, `HermiteFit`, `CubicFit`, `LeastSquaresFit`) evaluates as its curve does and has
/// `curve()`, `tails()`, `size()`, `make_adjoint()`, `adjoint(acc, ...)` and `tangent(...)`; a fit takes its axis by
/// value (a `SortedAxis` shares its knots among copies, so a copy is cheap).
///
/// The headers: `interp/axis.hpp` (`UniformAxis`, `SortedAxis`, the cell of a query), `interp/curve.hpp` (`Curve`,
/// `CurveView`, `NodeAdjoint`, `Tails`), `interp/fit.hpp` (`fit_linear`, `fit_step`, `fit_hermite`, the fits' common
/// base), `interp/slopes.hpp` (the slope rules: splines natural, clamped, not-a-knot and periodic; Bessel, secant
/// mean, PCHIP, Akima and modified Akima, QuantLib's Fritsch-Butland, Kruger and harmonic; the Hyman filters),
/// `interp/cubic.hpp` (`fit_cubic`), `interp/least_squares.hpp` (`fit_least_squares`, the least-squares natural spline
/// with a roughness penalty) and `interp/data.hpp` (the plain data a kernel takes; target independent, in namespace
/// `vx::interpolation`).

#include "vx/math/interp/axis.hpp"
#include "vx/math/interp/cubic.hpp"
#include "vx/math/interp/curve.hpp"
#include "vx/math/interp/data.hpp"
#include "vx/math/interp/fit.hpp"
#include "vx/math/interp/least_squares.hpp"
#include "vx/math/interp/slopes.hpp"
