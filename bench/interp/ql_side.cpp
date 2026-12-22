// QuantLib's side of compare.cpp (see timing.hpp).

#include "timing.hpp"

#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/forwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/version.hpp>

namespace interp_compare {

    namespace {
        struct Curves {
            QuantLib::LinearInterpolation lin;
            QuantLib::ForwardFlatInterpolation ffl;
            QuantLib::BackwardFlatInterpolation bfl;
            QuantLib::CubicNaturalSpline cub;
            Curves(const std::vector<double>& x, const std::vector<double>& y)
                : lin(x.begin(), x.end(), y.begin()), ffl(x.begin(), x.end(), y.begin()),
                  bfl(x.begin(), x.end(), y.begin()), cub(x.begin(), x.end(), y.begin()) {}
        };
    } // namespace

    QlValues ql_values(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& xq) {
        const Curves c(x, y);
        const std::size_t q = xq.size();
        QlValues v{std::vector<double>(q), std::vector<double>(q), std::vector<double>(q), std::vector<double>(q),
                   std::vector<double>(q)};
        for (std::size_t i = 0; i < q; ++i) {
            v.lin[i] = c.lin(xq[i], true);
            v.ffl[i] = c.ffl(xq[i], true);
            v.bfl[i] = c.bfl(xq[i], true);
            v.cub[i] = c.cub(xq[i], true);
            v.cub_d[i] = c.cub.derivative(xq[i], true);
        }
        return v;
    }

    QlTimes ql_times(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& xq) {
        const Curves c(x, y);
        const std::size_t q = xq.size();
        std::vector<double> out(q), slope(q);
        const auto one = [&](const auto& interp) {
            return time_ns(q, [&] {
                for (std::size_t i = 0; i < q; ++i) {
                    out[i] = interp(xq[i], true);
                }
                g_sink = out[q / 2];
            });
        };
        QlTimes t{};
        t.lin = one(c.lin);
        t.ffl = one(c.ffl);
        t.bfl = one(c.bfl);
        t.cub = one(c.cub);
        t.cub_d = time_ns(q, [&] {
            for (std::size_t i = 0; i < q; ++i) {
                out[i] = c.cub(xq[i], true);
                slope[i] = c.cub.derivative(xq[i], true);
            }
            g_sink = out[q / 2] + slope[q / 2];
        });
        return t;
    }

    const char* ql_version() { return QL_VERSION; }

    std::vector<QlCubic> ql_cubics(const std::vector<double>& x, const std::vector<double>& y,
                                   const std::vector<double>& xq) {
        using Ci = QuantLib::CubicInterpolation;
        struct Scheme {
            const char* name;
            Ci::DerivativeApprox da;
            bool monotonic;
            Ci::BoundaryCondition end;
        };
        const Scheme schemes[] = {
            {"Spline", Ci::Spline, false, Ci::SecondDerivative},
            {"NotAKnot", Ci::Spline, false, Ci::NotAKnot},
            {"Parabolic", Ci::Parabolic, false, Ci::SecondDerivative},
            {"Parab.mono", Ci::Parabolic, true, Ci::SecondDerivative},
            {"FritschBut", Ci::FritschButland, false, Ci::SecondDerivative},
            {"Akima", Ci::Akima, false, Ci::SecondDerivative},
            {"Kruger", Ci::Kruger, false, Ci::SecondDerivative},
            {"Harmonic", Ci::Harmonic, false, Ci::SecondDerivative},
            {"Spline.mono", Ci::Spline, true, Ci::SecondDerivative},
        };
        const std::size_t n = x.size();
        const std::size_t reps = std::max<std::size_t>(1, (std::size_t{1} << 16) / n);
        std::vector<QlCubic> out;
        for (const Scheme& s : schemes) {
            const Ci f(x.begin(), x.end(), y.begin(), s.da, s.monotonic, s.end, 0.0, s.end, 0.0);
            QlCubic c{s.name, 0.0, std::vector<double>(xq.size())};
            for (std::size_t i = 0; i < xq.size(); ++i) {
                c.values[i] = f(xq[i], true);
            }
            c.fit_ns = time_ns(reps, [&] {
                for (std::size_t r = 0; r < reps; ++r) {
                    const Ci g(x.begin(), x.end(), y.begin(), s.da, s.monotonic, s.end, 0.0, s.end, 0.0);
                    g_sink = g(x[n / 2], true);
                }
            });
            out.push_back(std::move(c));
        }
        return out;
    }

} // namespace interp_compare
