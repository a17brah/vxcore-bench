// Shared by compare.cpp and ql_side.cpp: the timer, and QuantLib's side behind plain functions (ql_side.cpp is built
// with GCC's default contraction, as a user's build of QuantLib would be; compare.cpp with vxcore's -ffp-contract=off).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>

namespace interp_compare {

    inline volatile double g_sink;

    /// ns per query of `f`, which handles `q` queries: the best of 7 calls after one warm-up.
    template<class F>
    double time_ns(std::size_t q, F f) {
        using Clock = std::chrono::steady_clock;
        f();
        double best = 1e300;
        for (int run = 0; run < 7; ++run) {
            const auto t0 = Clock::now();
            f();
            const auto t1 = Clock::now();
            best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(q));
        }
        return best;
    }

    struct QlValues {
        std::vector<double> lin, ffl, bfl, cub, cub_d;
    };
    struct QlTimes {
        double lin, ffl, bfl, cub, cub_d;
    };

    /// QuantLib's LinearInterpolation, ForwardFlatInterpolation, BackwardFlatInterpolation and CubicNaturalSpline
    /// (value, and value plus derivative) at the queries, extrapolation allowed.
    QlValues ql_values(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& xq);
    QlTimes ql_times(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& xq);
    const char* ql_version();

    /// One scheme of QuantLib's CubicInterpolation: its values at the queries and the time of one fit (construction,
    /// which runs `update()`), in ns.
    struct QlCubic {
        const char* name;
        double fit_ns;
        std::vector<double> values;
    };

    /// The schemes, in this order: Spline natural, Spline not-a-knot, Parabolic, Parabolic monotonic, FritschButland,
    /// Akima, Kruger, Harmonic, Spline natural monotonic (ends: second derivative 0 unless not-a-knot).
    std::vector<QlCubic> ql_cubics(const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<double>& xq);

} // namespace interp_compare
