// Values and speed of the interpolation curves of vxcore (<vx/math/interp.hpp>, `vx::array::interpolate*`) next to
// QuantLib's (LinearInterpolation, ForwardFlatInterpolation, BackwardFlatInterpolation, CubicNaturalSpline). SciPy's
// side is `scipy_side.py`, which reads the files this program writes. Built and run by `run.sh`; not part of the
// library's build.
//
// Every case is a set of knots (uniform or not, n of them) and values, and 2^20 random queries over the knots plus 5%
// of tail on each side, one query in 16 exactly on a knot. The curves are matched to QuantLib's conventions: linear and
// cubic extend their end polynomial (`Extrap::extend`), the steps are flat beyond the knots; `ForwardFlat` is
// `StepSide::flat_left` (y_i on [x_i, x_i+1)) and `BackwardFlat` is `flat_right` (y_i+1 on (x_i, x_i+1]).
//
// A second table puts each slope rule of `fit_cubic` next to the scheme of QuantLib's CubicInterpolation that computes
// the same slopes (values on the first 2^16 queries, and the time of one fit), and the file for scipy_side.py carries
// the values of the rules SciPy has (not-a-knot, PCHIP, Akima, makima). QuantLib's Akima has its own end slopes: it
// is compared on the cells whose slopes read no end (x_2 to x_n-3).
//
// QuantLib's calls are in ql_side.cpp, built with GCC's default contraction (timing.hpp).
//
// Differences inside the knots are in ulps of the curve's scale, max |y| (a relative error near a zero of the curve
// would say nothing); in the tails, in ulps of max(scale, |value|): an extended cubic grows like t^3 there. Times are
// ns per query, the best of 7 passes over the 2^20 queries, pinned to one core by `run.sh`.

#include "timing.hpp"

#include <vx/array.hpp>
#include <vx/math/interp.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

    using namespace vx::math::interp;
    using interp_compare::g_sink;
    using interp_compare::time_ns;

    struct Rng {
        std::uint64_t s;
        double unit() noexcept {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<double>(s >> 11) * 0x1p-53;
        }
    };

    /// Max and mean of |a - b| inside the knots, in ulps of the curve's scale; and the max in the tails, in ulps of
    /// max(scale, |b|) (an extended cubic grows like t^3 there, and so does the rounding of any formula for it).
    struct Diff {
        double max = 0.0, mean = 0.0, tail = 0.0;
    };

    Diff diff_ulps(const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& xq, double lo,
                   double hi, double scale) {
        const auto ulp = [](double v) { return std::nextafter(v, INFINITY) - v; };
        Diff d;
        std::size_t inside = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (xq[i] >= lo && xq[i] <= hi) {
                const double e = std::abs(a[i] - b[i]) / ulp(scale);
                d.max = std::max(d.max, e);
                d.mean += e;
                ++inside;
            } else {
                d.tail = std::max(d.tail, std::abs(a[i] - b[i]) / ulp(std::max(scale, std::abs(b[i]))));
            }
        }
        d.mean /= static_cast<double>(inside);
        return d;
    }

    template<class... Args>
    std::string fmt_line(const char* format, Args... args) {
        char buf[256];
        std::snprintf(buf, sizeof buf, format, args...);
        return buf;
    }

    void write(std::FILE* f, const std::vector<double>& v) { std::fwrite(v.data(), sizeof(double), v.size(), f); }

    struct Case {
        const char* name;
        bool uniform;
        std::size_t n;
    };

    /// One case: the values of every curve (accuracy against QuantLib, and a file for scipy_side.py), then the times.
    void run_case(const Case& c, const std::string& dump_dir, std::vector<std::string>& rule_lines) {
        constexpr std::size_t q = std::size_t{1} << 20;
        constexpr std::size_t q_dump = std::size_t{1} << 16;
        Rng rng{0x5EEDu + c.n * 7 + (c.uniform ? 1 : 0)};
        const std::size_t n = c.n;

        // Knots: uniform on [0, 30], or gaps growing like a curve's pillars (dense short end, sparse long end).
        std::vector<double> x(n);
        if (c.uniform) {
            for (std::size_t i = 0; i < n; ++i) {
                x[i] = 30.0 * static_cast<double>(i) / static_cast<double>(n - 1);
            }
        } else {
            double acc = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                x[i] = acc;
                acc += (0.2 + rng.unit()) * std::exp(3.0 * static_cast<double>(i) / static_cast<double>(n));
            }
            const double k = 30.0 / x[n - 1];
            for (double& e : x) {
                e *= k;
            }
        }
        std::vector<double> y(n);
        double scale = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            y[i] = 1.0 + 0.5 * std::sin(0.3 * x[i]) + 0.1 * (rng.unit() - 0.5);
            scale = std::max(scale, std::abs(y[i]));
        }
        std::vector<double> xq(q);
        for (std::size_t i = 0; i < q; ++i) {
            xq[i] = (i % 16 == 5) ? x[static_cast<std::size_t>(rng.unit() * static_cast<double>(n))]
                                  : -1.5 + 33.0 * rng.unit();
        }
        const Tails ext{Extrap::extend, Extrap::extend};
        const SortedAxis sorted(x);
        const auto lin = fit_linear(sorted, y, ext).curve();
        const auto ffl = fit_step(sorted, y, StepSide::flat_left).curve();
        const auto bfl = fit_step(sorted, y, StepSide::flat_right).curve();
        const auto cub = fit_cubic(sorted, y, NaturalSpline{}, ext).curve();

        std::vector<double> v_lin(q), v_ffl(q), v_bfl(q), v_cub(q), v_cub_d(q);
        vx::array::interpolate(lin.data(), xq, v_lin);
        vx::array::interpolate(ffl.data(), xq, v_ffl);
        vx::array::interpolate(bfl.data(), xq, v_bfl);
        vx::array::interpolate_with_slope(cub.data(), xq, v_cub, v_cub_d);
        const interp_compare::QlValues ql = interp_compare::ql_values(x, y, xq);
        const std::vector<double>& l_lin = ql.lin;
        const std::vector<double>& l_ffl = ql.ffl;
        const std::vector<double>& l_bfl = ql.bfl;
        const std::vector<double>& l_cub = ql.cub;
        const std::vector<double>& l_cub_d = ql.cub_d;
        double dscale = 0.0;
        for (const double e : l_cub_d) {
            dscale = std::max(dscale, std::abs(e));
        }
        const Diff e_lin = diff_ulps(v_lin, l_lin, xq, x.front(), x.back(), scale);
        const Diff e_ffl = diff_ulps(v_ffl, l_ffl, xq, x.front(), x.back(), scale);
        const Diff e_bfl = diff_ulps(v_bfl, l_bfl, xq, x.front(), x.back(), scale);
        const Diff e_cub = diff_ulps(v_cub, l_cub, xq, x.front(), x.back(), scale);
        const Diff e_cub_d = diff_ulps(v_cub_d, l_cub_d, xq, x.front(), x.back(), dscale);

        // The slope rules: values on the dumped queries, against QuantLib's scheme where it has one, and fit times.
        const std::vector<double> xd(xq.begin(), xq.begin() + q_dump);
        const std::vector<interp_compare::QlCubic> qc = interp_compare::ql_cubics(x, y, xd);
        const std::size_t reps = std::max<std::size_t>(1, (std::size_t{1} << 16) / n);
        const auto rule_values = [&](const auto& rule) {
            std::vector<double> v(q_dump);
            vx::array::interpolate(fit_cubic(sorted, y, rule, ext).curve().data(), xd, v);
            return v;
        };
        const auto fit_time = [&](const auto& rule) {
            return time_ns(reps, [&] {
                for (std::size_t r = 0; r < reps; ++r) {
                    g_sink = fit_cubic(sorted, y, rule, ext).slopes()[n / 2];
                }
            });
        };
        const auto rule_row = [&](const char* vx_name, const auto& rule, int ql_index) {
            const std::vector<double> v = rule_values(rule);
            const double t = fit_time(rule);
            if (ql_index < 0) {
                rule_lines.push_back(fmt_line("%-10s %5zu %-22s %-12s %7s %6s %7s %10.0f %10s %7s", c.name, n, vx_name,
                                              "-", "-", "-", "-", t, "-", "-"));
                return v;
            }
            const interp_compare::QlCubic& ql = qc[static_cast<std::size_t>(ql_index)];
            const bool akima = std::string(ql.name) == "Akima";
            const double lo = akima ? x[2] : x.front(), hi = akima ? x[n - 3] : x.back();
            const Diff e = diff_ulps(v, ql.values, xd, lo, hi, scale);
            char tail[16];
            std::snprintf(tail, sizeof tail, "%.1f", e.tail);
            rule_lines.push_back(fmt_line("%-10s %5zu %-22s %-12s %7.1f %6.3f %7s %10.0f %10.0f %6.2fx", c.name, n,
                                          vx_name, ql.name, e.max, e.mean, akima ? "-" : tail, t, ql.fit_ns,
                                          ql.fit_ns / t));
            return v;
        };
        (void)rule_row("NaturalSpline", NaturalSpline{}, 0);
        const std::vector<double> v_nak = rule_row("NotAKnot", NotAKnot{}, 1);
        (void)rule_row("Bessel", Bessel{}, 2);
        (void)rule_row("HymanExtended<Bessel>", HymanExtended<Bessel>{}, 3);
        (void)rule_row("QuantLibFritschButland", QuantLibFritschButland{}, 4);
        const std::vector<double> v_akima = rule_row("Akima", Akima{}, 5);
        (void)rule_row("Kruger", Kruger{}, 6);
        (void)rule_row("Harmonic", Harmonic{}, 7);
        (void)rule_row("HymanExt<NaturalSpl>", HymanExtended<NaturalSpline>{}, 8);
        const std::vector<double> v_pchip = rule_row("Pchip", Pchip{}, -1);
        const std::vector<double> v_makima = rule_row("ModifiedAkima", ModifiedAkima{}, -1);
        (void)rule_row("Hyman<SecantMean>", Hyman<SecantMean>{}, -1);
        (void)rule_row("SecantMean", SecantMean{}, -1);
        (void)rule_row("ClampedSpline{0, 0}", ClampedSpline{0.0, 0.0}, -1);

        if (!dump_dir.empty()) {
            const std::string path = dump_dir + "/" + c.name + ".bin";
            std::FILE* f = std::fopen(path.c_str(), "wb");
            if (f != nullptr) {
                const std::uint64_t head[3] = {n, q_dump, c.uniform ? 1u : 0u};
                std::fwrite(head, sizeof head, 1, f);
                write(f, x);
                write(f, y);
                const auto first = [&](const std::vector<double>& v) {
                    return std::vector<double>(v.begin(), v.begin() + q_dump);
                };
                for (const std::vector<double>* v : std::initializer_list<const std::vector<double>*>{
                         &xq, &v_lin, &v_ffl, &v_bfl, &v_cub, &v_cub_d, &l_lin, &l_ffl, &l_bfl, &l_cub, &l_cub_d}) {
                    write(f, first(*v));
                }
                for (const std::vector<double>* v :
                     std::initializer_list<const std::vector<double>*>{&v_nak, &v_pchip, &v_akima, &v_makima}) {
                    write(f, *v);
                }
                std::fclose(f);
            }
        }

        // Times: QuantLib's call on one double; the library's curve on one double; the dispatched span kernel.
        std::vector<double> out(q), slope(q);
        const auto time_vx_double = [&](const auto& curve) {
            const auto view = curve.view();
            return time_ns(q, [&] {
                for (std::size_t i = 0; i < q; ++i) {
                    out[i] = view(xq[i]);
                }
                g_sink = out[q / 2];
            });
        };
        const auto time_span = [&](const auto& curve) {
            const auto data = curve.data();
            return time_ns(q, [&] { vx::array::interpolate(data, xq, out); });
        };
        const auto row = [&](const char* curve, const Diff& e, double ql, double vxd, double span, double uspan) {
            std::printf("%-10s %5zu %-8s %7.1f %6.3f %7.1f %9.2f %9.2f %9.2f", c.name, n, curve, e.max, e.mean, e.tail,
                        ql, vxd, span);
            if (uspan > 0.0) {
                std::printf(" %9.2f %7.1fx\n", uspan, ql / uspan);
            } else {
                std::printf(" %9s %7.1fx\n", "-", ql / span);
            }
        };

        double u_lin = 0.0, u_ffl = 0.0, u_cub = 0.0;
        if (c.uniform) {
            const auto uaxis = UniformAxis(0.0, 30.0 / static_cast<double>(n - 1), n);
            u_lin = time_span(fit_linear(uaxis, y, ext).curve());
            u_ffl = time_span(fit_step(uaxis, y, StepSide::flat_left).curve());
            u_cub = time_span(fit_cubic(uaxis, y, NaturalSpline{}, ext).curve());
        }
        const interp_compare::QlTimes qt = interp_compare::ql_times(x, y, xq);
        row("linear", e_lin, qt.lin, time_vx_double(lin), time_span(lin), u_lin);
        row("fwdflat", e_ffl, qt.ffl, time_vx_double(ffl), time_span(ffl), u_ffl);
        row("bckflat", e_bfl, qt.bfl, time_vx_double(bfl), time_span(bfl), 0.0);
        row("natural", e_cub, qt.cub, time_vx_double(cub), time_span(cub), u_cub);
        const double ql_vd = qt.cub_d;
        const auto cdata = cub.data();
        const double vx_vd = time_ns(q, [&] { vx::array::interpolate_with_slope(cdata, xq, out, slope); });
        std::printf("%-10s %5zu %-8s %7.1f %6.3f %7.1f %9.2f %9s %9.2f %9s %7.1fx\n", c.name, n, "nat+d/dx",
                    e_cub_d.max, e_cub_d.mean, e_cub_d.tail, ql_vd, "-", vx_vd, "-", ql_vd / vx_vd);
    }

} // namespace

int main(int argc, char** argv) {
    const std::string dump_dir = argc > 1 ? argv[1] : "";
    std::vector<std::string> rule_lines;
    std::printf("vxcore %s against QuantLib %s; 2^20 random queries (1 in 16 on a knot), 5%% of tail on each side.\n",
                std::string(vx::target::name(vx::target::active())).c_str(), interp_compare::ql_version());
    std::printf(
        "diff: |vx - QuantLib| inside the knots in ulps of max|y| (max|f'| for the slope), max and mean; in the "
        "tails, max in ulps of max(max|y|, |value|).\n");
    std::printf("ns per query: QuantLib (one double, binary search), vx on one double (sorted axis), vx span kernel "
                "(sorted axis), vx span kernel on a uniform axis where the knots are uniform; speed-up QuantLib / best "
                "vx span.\n\n");
    std::printf("%-10s %5s %-8s %7s %6s %7s %9s %9s %9s %9s %8s\n", "knots", "n", "curve", "in max", "mean", "tails",
                "QuantLib", "vx dbl", "vx span", "vx unif", "speedup");
    for (const Case& c : {Case{"unif8", true, 8}, Case{"unif32", true, 32}, Case{"unif128", true, 128},
                          Case{"unif1024", true, 1024}, Case{"pill8", false, 8}, Case{"pill32", false, 32},
                          Case{"pill128", false, 128}, Case{"pill1024", false, 1024}}) {
        run_case(c, dump_dir, rule_lines);
    }
    std::printf("\nThe slope rules of fit_cubic and QuantLib's CubicInterpolation schemes: |vx - QuantLib| on 2^16 "
                "queries in ulps of max|y| (Akima: cells x_2 to x_n-3 only, its end slopes differ); ns per fit (vx: "
                "slopes, their Jacobian state and the coefficients; QuantLib: construction with update()).\n\n");
    std::printf("%-10s %5s %-22s %-12s %7s %6s %7s %10s %10s %7s\n", "knots", "n", "vx rule", "QuantLib", "in max",
                "mean", "tails", "vx fit", "QL fit", "QL/vx");
    for (const std::string& line : rule_lines) {
        std::printf("%s\n", line.c_str());
    }
    return 0;
}
