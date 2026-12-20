// Speed of vxcore's implied Black volatility (vx/math/black.hpp, Jaeckel's "Let's Be Rational" with a tabulated
// guess) on this machine: one option at a time (`double`), one batch at a time (the native batch of the build and a
// Pair of it), and the span kernels of vx/array.hpp, which sort each chunk by branch. Built once per width with the
// variant's src/ compiled in (an ordinary build: the kernels are this file's target). The guess and erfcx tables are
// read with gathers in the batch paths, so the ratio of the batch paths to `double` shows what gathers cost here.
//
// Two datasets, as tools/lbr_compare in vxcore: the 20 |x| slices of Jaeckel's timing program (OTM calls, half
// log-spaced in price, half linear in s) and a random sweep (95% x in [-30, 30], 5% in [-500, 500], s log-uniform in
// [1e-8, 30], calls and puts). Prices come from vxcore's own normalised_black; only the time is measured here.
// Output: median of REPS interleaved passes, ns per option. Usage: implied_vol [N per dataset] [reps]

#include "vx/array.hpp"
#include "vx/math/black.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {

    volatile double g_sink;

    struct Columns {
        std::vector<double> beta, x, s, q, price, forward, strike, t;
        void add(double xv, double sv, double qv, double bv) {
            const double f = 100.0, k = f * std::exp(-xv);
            beta.push_back(bv);
            x.push_back(xv);
            s.push_back(sv);
            q.push_back(qv);
            price.push_back(bv * std::sqrt(f * k));
            forward.push_back(f);
            strike.push_back(k);
            t.push_back(0.25 + 0.5 * static_cast<double>(x.size() % 7));
        }
    };

    Columns timing_set(std::size_t n_total) {
        static constexpr std::array<double, 20> xs = {0.0, 1e-14, 1e-8, 1e-4, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5,
                                                      1.0, 2.0,   4.0,  8.0,  16.0,  32.0, 64.0, 128.0, 256.0, 512.0};
        const double eps = std::numeric_limits<double>::epsilon(), dmin = std::numeric_limits<double>::min();
        const double dmax = std::numeric_limits<double>::max();
        const std::size_t m = std::max<std::size_t>(4, n_total / xs.size()), m1 = m / 2;
        using vx::math::normalised_black;
        using vx::math::normalised_implied_black_volatility;
        Columns c;
        for (const double xa : xs) {
            const double x = -xa, q = 1.0;
            const double s_mid = std::sqrt(std::max(2.0 * xa, eps));
            const double b_mid = normalised_black(x, s_mid, q);
            double b_min = 2.0 * dmin;
            for (unsigned i = 2; i < 65535; ++i) {
                b_min = i * dmin;
                const double s0 = normalised_implied_black_volatility(b_min, x, q);
                if (s0 > dmin && normalised_black(x, s0, q) >= dmin) break;
            }
            double s_max = dmax;
            for (unsigned i = 1; i < 100000 && s_max >= dmax; ++i)
                s_max = normalised_implied_black_volatility(std::exp(0.5 * x) * (1.0 - i * eps), x, q);
            const double lb = std::log(b_min), dlb = (std::log(b_mid) - lb) / static_cast<double>(m1 - 1);
            const double ds = (s_max - s_mid) / static_cast<double>(m - m1);
            for (std::size_t i = 0; i < m; ++i) {
                const double s = i < m1 ? normalised_implied_black_volatility(b_min * std::exp(i * dlb), x, q)
                                        : s_mid + static_cast<double>(i - m1 + 1) * ds;
                const double b = normalised_black(x, s, q);
                if (b > 0.0 && b < std::exp(0.5 * x) && s > 0.0 && s < dmax) c.add(x, s, q, b);
            }
        }
        return c;
    }

    Columns random_set(std::size_t n) {
        std::mt19937_64 rng(0xC0FFEE12345678ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0), x30(-30.0, 30.0), x500(-500.0, 500.0);
        std::uniform_real_distribution<double> ls(std::log(1e-8), std::log(30.0));
        const double dmin = std::numeric_limits<double>::min();
        Columns c;
        while (c.x.size() < n) {
            const double x = u01(rng) < 0.05 ? x500(rng) : x30(rng);
            const double s = std::exp(ls(rng));
            const double q = u01(rng) < 0.5 ? 1.0 : -1.0;
            const double tx = q < 0.0 ? -x : x;
            const double b_otm = vx::math::normalised_black(-std::abs(x), s, 1.0);
            if (!(b_otm > 2.0 * dmin && b_otm < std::exp(-0.5 * std::abs(x)))) continue;
            const double b = vx::math::normalised_black(x, s, q);
            const double intr = tx <= 0.0 ? 0.0 : 2.0 * std::sinh(0.5 * tx);
            if (!(b > intr && b < std::exp(0.5 * tx) && b - intr > 2.0 * dmin)) continue;
            c.add(x, s, q, b);
        }
        return c;
    }

    template<class B>
    void batch_niv(const Columns& c, double* out) {
        constexpr std::size_t w = B::lanes;
        for (std::size_t i = 0; i < c.x.size(); i += w) {
            const std::size_t m = std::min(w, c.x.size() - i);
            vx::math::normalised_implied_black_volatility(B::load_first(c.beta.data() + i, m),
                                                          B::load_first(c.x.data() + i, m),
                                                          B::load_first(c.q.data() + i, m))
                .store_first(out + i, m);
        }
    }

    template<class B>
    void batch_nb(const Columns& c, double* out) {
        constexpr std::size_t w = B::lanes;
        for (std::size_t i = 0; i < c.x.size(); i += w) {
            const std::size_t m = std::min(w, c.x.size() - i);
            vx::math::normalised_black(B::load_first(c.x.data() + i, m), B::load_first(c.s.data() + i, m),
                                       B::load_first(c.q.data() + i, m))
                .store_first(out + i, m);
        }
    }

    struct Variant {
        const char* name;
        std::function<void(const Columns&, double*)> run;
        std::vector<double> ns;
    };

    void time_group(const char* set, const char* fn, const Columns& c, std::vector<Variant> vs, int reps) {
        const std::size_t n = c.x.size();
        std::vector<double> out(n);
        for (auto& v : vs) v.run(c, out.data());
        for (int r = 0; r < reps; ++r) {
            for (auto& v : vs) {
                const auto t0 = std::chrono::steady_clock::now();
                v.run(c, out.data());
                const auto t1 = std::chrono::steady_clock::now();
                g_sink = out[n / 2];
                v.ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(n));
            }
        }
        for (auto& v : vs) {
            std::sort(v.ns.begin(), v.ns.end());
            const double med = v.ns[v.ns.size() / 2], lo = v.ns.front(), hi = v.ns.back();
            std::printf("%-8s %-12s %-14s %8.2f ns   (min %.2f, max %.2f)\n", set, fn, v.name, med, lo, hi);
        }
    }

    void time_set(const char* name, const Columns& c, int reps) {
        using Native = vx::Batch<double>;
        using Pair = vx::Batch<double, vx::abi::Pair<vx::abi::Native>>;
        time_group(name, "niv", c,
                   {{"double",
                     [](const Columns& c, double* o) {
                         for (std::size_t i = 0; i < c.x.size(); ++i)
                             o[i] = vx::math::normalised_implied_black_volatility(c.beta[i], c.x[i], c.q[i]);
                     }, {}},
                    {"batch", [](const Columns& c, double* o) { batch_niv<Native>(c, o); }, {}},
                    {"pair", [](const Columns& c, double* o) { batch_niv<Pair>(c, o); }, {}},
                    {"span",
                     [](const Columns& c, double* o) {
                         vx::array::normalised_implied_black_volatility(c.beta, c.x, c.q,
                                                                        std::span<double>(o, c.x.size()));
                     }, {}}},
                   reps);
        time_group(name, "iv", c,
                   {{"double",
                     [](const Columns& c, double* o) {
                         for (std::size_t i = 0; i < c.x.size(); ++i)
                             o[i] = vx::math::implied_black_volatility(c.price[i], c.forward[i], c.strike[i], c.t[i],
                                                                       c.q[i]);
                     }, {}},
                    {"span",
                     [](const Columns& c, double* o) {
                         vx::array::implied_black_volatility(c.price, c.forward, c.strike, c.t, c.q,
                                                             std::span<double>(o, c.x.size()));
                     }, {}}},
                   reps);
        time_group(name, "black", c,
                   {{"double",
                     [](const Columns& c, double* o) {
                         for (std::size_t i = 0; i < c.x.size(); ++i)
                             o[i] = vx::math::normalised_black(c.x[i], c.s[i], c.q[i]);
                     }, {}},
                    {"batch", [](const Columns& c, double* o) { batch_nb<Native>(c, o); }, {}},
                    {"pair", [](const Columns& c, double* o) { batch_nb<Pair>(c, o); }, {}}},
                   reps);
    }

} // namespace

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 2000000;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 9;
    std::printf("implied_vol: lanes=%zu N=%zu reps=%d\n", vx::Batch<double>::lanes, n, reps);
    time_set("timing", timing_set(n), reps);
    time_set("random", random_set(n), reps);
}
