// vxcore vs Intel SVML (default and _ha tiers) vs glibc libmvec vs SLEEF (inlined), at one vector width:
// W=4 (AVX2, compile with -march=x86-64-v3) or W=8 (AVX-512, -march=x86-64-v4). ns/element and max ULP.
//
// Timing is built for a noisy machine (a shared 2-vCPU cloud VM): the contestants of a row are timed in interleaved
// rounds (XBENCH_ROUNDS, default 40; the order rotates every round), so a burst of noise hits all of them alike
// instead of one. The ns columns are the minimum over the rounds (the cost without interference). "margin" compares
// vxcore with the faster of SVML default and libmvec *within each round* (paired ratio best/vxcore - 1) and prints
// the median and the 10th..90th percentile of those ratios: a margin whose whole range is above 0 is a real lead.
#include <vx/math.hpp>
#include "math_list.hpp"
#include "math_reference.hpp"
#include <immintrin.h>
#include <cstring>
#include <stdint.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#if W == 4
#include <sleefinline_avx2.h>
using R = __m256d;
#define LOAD _mm256_loadu_pd
#define STORE _mm256_storeu_pd
#define SV(n) __svml_##n##4_l9
#define SVHA(n) __svml_##n##4_ha_l9
#define MV(n) _ZGVdN4v_##n
#define MV2(n) _ZGVdN4vv_##n
#define SL(n, t) Sleef_##n##d4_##t##avx2
#elif W == 8
#include <sleefinline_avx512f.h>
using R = __m512d;
#define LOAD _mm512_loadu_pd
#define STORE _mm512_storeu_pd
#define SV(n) __svml_##n##8_z0
#define SVHA(n) __svml_##n##8_ha_z0
#define MV(n) _ZGVeN8v_##n
#define MV2(n) _ZGVeN8vv_##n
#define SL(n, t) Sleef_##n##d8_##t##avx512f
#endif
using V = vx::Batch<double>;
static_assert(V::lanes == W, "compile W=4 with -march=x86-64-v3 and W=8 with -march=x86-64-v4");

#define DSV(n) extern "C" R SV(n)(R); extern "C" R SVHA(n)(R);
#define DMV(n) extern "C" R MV(n)(R);
DSV(exp) DSV(exp2) DSV(expm1) DSV(log) DSV(log2) DSV(log10) DSV(log1p) DSV(cbrt) DSV(sinh) DSV(cosh) DSV(tanh)
DSV(erf) DSV(erfc) DSV(sin) DSV(cos) DSV(tan) DSV(asin) DSV(acos) DSV(atan) DSV(cdfnorm) DSV(cdfnorminv) DSV(erfinv)
DSV(asinh) DSV(acosh) DSV(atanh)
extern "C" R SV(pow)(R, R); extern "C" R SVHA(pow)(R, R); extern "C" R MV2(pow)(R, R);
DMV(exp) DMV(exp2) DMV(expm1) DMV(log) DMV(log2) DMV(log10) DMV(log1p) DMV(cbrt) DMV(sinh) DMV(cosh) DMV(tanh)
DMV(erf) DMV(erfc) DMV(sin) DMV(cos) DMV(tan) DMV(asin) DMV(acos) DMV(atan)
DMV(asinh) DMV(acosh) DMV(atanh)

template<class G> [[gnu::noinline]] void run(G g, const double* x, double* o, std::size_t n) {
    for (std::size_t i = 0; i < n; i += W) STORE(o + i, g(LOAD(x + i)));
}
template<class G> [[gnu::noinline]] void run2(G g, const double* x, const double* y, double* o, std::size_t n) {
    for (std::size_t i = 0; i < n; i += W) STORE(o + i, g(LOAD(x + i), LOAD(y + i)));
}
// One timed block of one contestant: ns per element. About 1-5 ms, short enough that many rounds fit.
using Block = std::function<double()>;
constexpr int k_block_iters = 150;
template<class G> Block block1(G g, const std::vector<double>& x, std::vector<double>& o) {
    return [g, &x, &o] {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < k_block_iters; ++k) run(g, x.data(), o.data(), x.size());
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(k_block_iters) * x.size());
    };
}
template<class G> Block block2(G g, const std::vector<double>& x, const std::vector<double>& y, std::vector<double>& o) {
    return [g, &x, &y, &o] {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < k_block_iters; ++k) run2(g, x.data(), y.data(), o.data(), x.size());
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(k_block_iters) * x.size());
    };
}
static int rounds() {
    const char* e = std::getenv("XBENCH_ROUNDS");
    const int r = e ? static_cast<int>(std::strtod(e, nullptr)) : 40;   // not atoi: glibc 2.38 renamed it
    return r < 3 ? 3 : r;
}
static double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const double p = q * (v.size() - 1);
    const std::size_t i = static_cast<std::size_t>(p);
    return i + 1 < v.size() ? v[i] + (p - i) * (v[i + 1] - v[i]) : v[i];
}
// Times the contestants (slot 0 = vxcore, 1 = SVML, 2 = SVML _ha, 3 = libmvec, 4 = SLEEF; empty = absent) in
// interleaved rounds after one warm-up round. t[i] = min ns; m = quantiles (10, 50, 90%) of the paired margin.
static void time_row(Block (&b)[5], double (&t)[5], double (&m)[3]) {
    const int n = rounds();
    std::vector<double> s[5], margin;
    for (int r = -1; r < n; ++r) {
        double now[5] = {NAN, NAN, NAN, NAN, NAN};
        for (int k = 0; k < 5; ++k) {
            const int i = (k + (r < 0 ? 0 : r)) % 5;
            if (b[i]) now[i] = b[i]();
        }
        if (r < 0) continue;
        for (int i = 0; i < 5; ++i)
            if (b[i]) s[i].push_back(now[i]);
        double rival = now[1];
        if (b[3] && now[3] < rival) rival = now[3];
        margin.push_back(rival / now[0] - 1);
    }
    for (int i = 0; i < 5; ++i) t[i] = b[i] ? *std::min_element(s[i].begin(), s[i].end()) : NAN;
    m[0] = quantile(margin, 0.1); m[1] = quantile(margin, 0.5); m[2] = quantile(margin, 0.9);
}
double ulp_err(double got, long double want) {
    if (std::isnan((double)want)) return -1;
    if (std::isnan(got)) return 1e9;
    double w = (double)want;
    if (got == w) return 0;
    if (std::isinf(w) || std::isinf(got)) return 1e9;
    double a = std::fabs(w);
    double u = a < 2.2250738585072014e-308 ? 4.9406564584124654e-324 : std::nextafter(a, INFINITY) - a;
    return (double)(std::fabsl((long double)got - want) / u);
}
template<class G> double maxulp(G g, int fn, double lo, double hi) {
    std::mt19937_64 gen(11); std::uniform_real_distribution<double> d(lo, hi);
    double m = 0, a[W], b[W];
    for (int i = 0; i < 200000 / W; ++i) {
        for (double& v : a) v = d(gen);
        STORE(b, g(LOAD(a)));
        for (int j = 0; j < W; ++j) m = std::max(m, ulp_err(b[j], vxt::reference(fn, a[j], 0.0, b[j])));
    }
    return m;
}
// pow: x in [lo, hi], y uniform in [-ylim, ylim]; pairs with a non-finite or subnormal-range result are redrawn.
static void pow_args(double lo, double hi, double ylim, std::uint64_t seed, double* x, double* y, std::size_t n) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> dx(lo, hi), dy(-ylim, ylim);
    for (std::size_t i = 0; i < n; ++i) {
        do { x[i] = dx(gen); y[i] = dy(gen); } while (!(std::fabs(y[i] * std::log(x[i])) < 700.0));
    }
}
template<class G> double maxulp2(G g, int fn, double lo, double hi, double ylim) {
    double m = 0, a[W], c[W], b[W];
    for (int i = 0; i < 200000 / W; ++i) {
        pow_args(lo, hi, ylim, 11 + i, a, c, W);
        STORE(b, g(LOAD(a), LOAD(c)));
        for (int j = 0; j < W; ++j) m = std::max(m, ulp_err(b[j], vxt::reference(fn, a[j], c[j], b[j])));
    }
    return m;
}
static void print_row(const char* name, const double (&t)[5], const double (&u)[5], const double (&m)[3],
                      const char* tier) {
    std::printf("%-11s %7.3f %7.3f %7.3f %7.3f %7.3f | %6.2f %6.2f %6.2f %6.2f %6.2f | %+5.0f%% [%+4.0f,%+4.0f] %s\n",
                name, t[0], t[1], t[2], t[3], t[4], u[0], u[1], u[2], u[3], u[4], 100 * m[1], 100 * m[0], 100 * m[2],
                tier);
    std::fflush(stdout);
}
static int g_argc; static char** g_argv;
static bool want(const char* n) {
    return g_argc <= 1 || std::any_of(g_argv + 1, g_argv + g_argc, [&](const char* a) { return std::strcmp(a, n) == 0; });
}
#define ROW(name, svn, sleef, tier, lo, hi, has_mv, mvf)                                                          \
    if (want(#name)) {                                                                                             \
        std::vector<double> x(4096), o(4096);                                                                      \
        std::mt19937_64 gen(1); std::uniform_real_distribution<double> d(lo, hi);                                  \
        for (double& v : x) v = d(gen);                                                                            \
        const int fn = vxt::fn_##name;                                                                             \
        auto g0 = [](R v) { return vx::math::name(V::from_register(v)).data; };                                    \
        auto g1 = [](R v) { return SV(svn)(v); };                                                                  \
        auto g2 = [](R v) { return SVHA(svn)(v); };                                                                \
        auto g3 = [](R v) { return mvf(v); };                                                                      \
        auto g4 = [](R v) { return sleef(v); };                                                                    \
        Block b[5] = {block1(g0, x, o), block1(g1, x, o), block1(g2, x, o), Block{}, Block{}};                     \
        if (has_mv) b[3] = block1(g3, x, o);                                                                       \
        if (tier[0]) b[4] = block1(g4, x, o);                                                                      \
        double t[5], m[3], u[5] = {maxulp(g0, fn, lo, hi), maxulp(g1, fn, lo, hi), maxulp(g2, fn, lo, hi), NAN, NAN}; \
        if (has_mv) u[3] = maxulp(g3, fn, lo, hi);                                                                 \
        if (tier[0]) u[4] = maxulp(g4, fn, lo, hi);                                                                \
        time_row(b, t, m);                                                                                         \
        print_row(#name, t, u, m, tier);                                                                           \
    }
#define NOSL(v) (v)
int main(int argc, char** argv) {
    g_argc = argc; g_argv = argv;
    std::printf("width %d lanes, %d rounds\n%-11s %7s %7s %7s %7s %7s | %6s %6s %6s %6s %6s | margin [p10, p90]\n",
                W, rounds(), "min ns, ULP", "vxcore", "svml", "svml_ha", "libmvec", "sleef", "vxcore", "svml",
                "svml_ha", "libmvec", "sleef");
    ROW(exp, exp, SL(exp, u10), "u10", -50, 50, true, MV(exp))
    ROW(exp2, exp2, SL(exp2, u35), "u35", -70, 70, true, MV(exp2))
    ROW(expm1, expm1, SL(expm1, u10), "u10", -5, 5, true, MV(expm1))
    ROW(log, log, SL(log, u35), "u35", 1e-3, 1e3, true, MV(log))
    ROW(log2, log2, SL(log2, u35), "u35", 1e-3, 1e3, true, MV(log2))
    ROW(log10, log10, SL(log10, u10), "u10", 1e-3, 1e3, true, MV(log10))
    ROW(log1p, log1p, SL(log1p, u10), "u10", -0.5, 10, true, MV(log1p))
    ROW(cbrt, cbrt, SL(cbrt, u35), "u35", -1e3, 1e3, true, MV(cbrt))
    ROW(sinh, sinh, SL(sinh, u35), "u35", -30, 30, true, MV(sinh))
    ROW(cosh, cosh, SL(cosh, u35), "u35", -30, 30, true, MV(cosh))
    ROW(tanh, tanh, SL(tanh, u35), "u35", -5, 5, true, MV(tanh))
    ROW(erf, erf, SL(erf, u10), "u10", -6, 6, true, MV(erf))
    ROW(erfc, erfc, SL(erfc, u15), "u15", -6, 6, true, MV(erfc))
    ROW(sin, sin, SL(sin, u35), "u35", -10, 10, true, MV(sin))
    ROW(cos, cos, SL(cos, u35), "u35", -10, 10, true, MV(cos))
    ROW(tan, tan, SL(tan, u35), "u35", -10, 10, true, MV(tan))
    ROW(asin, asin, SL(asin, u35), "u35", -1, 1, true, MV(asin))
    ROW(acos, acos, SL(acos, u35), "u35", -1, 1, true, MV(acos))
    ROW(atan, atan, SL(atan, u35), "u35", -10, 10, true, MV(atan))
    ROW(asinh, asinh, SL(asinh, u10), "u10", -10, 10, true, MV(asinh))
    ROW(acosh, acosh, SL(acosh, u10), "u10", 1, 100, true, MV(acosh))
    ROW(atanh, atanh, SL(atanh, u10), "u10", -0.999, 0.999, true, MV(atanh))
    ROW(normal_cdf, cdfnorm, NOSL, "", -8, 8, false, MV(exp))
    ROW(normal_inv, cdfnorminv, NOSL, "", 1e-6, 1 - 1e-6, false, MV(exp))
    ROW(erfinv, erfinv, NOSL, "", -0.999999, 0.999999, false, MV(exp))
    if (want("pow")) {
        constexpr double lo = 1e-3, hi = 1e3, ylim = 50;
        std::vector<double> x(4096), y(4096), o(4096);
        pow_args(lo, hi, ylim, 1, x.data(), y.data(), x.size());
        auto g0 = [](R a, R b) { return vx::math::pow(V::from_register(a), V::from_register(b)).data; };
        auto g1 = [](R a, R b) { return SV(pow)(a, b); };
        auto g2 = [](R a, R b) { return SVHA(pow)(a, b); };
        auto g3 = [](R a, R b) { return MV2(pow)(a, b); };
        auto g4 = [](R a, R b) { return SL(pow, u10)(a, b); };
        Block b[5] = {block2(g0, x, y, o), block2(g1, x, y, o), block2(g2, x, y, o), block2(g3, x, y, o),
                      block2(g4, x, y, o)};
        const int fn = vxt::fn_pow;
        double t[5], m[3], u[5] = {maxulp2(g0, fn, lo, hi, ylim), maxulp2(g1, fn, lo, hi, ylim),
                                   maxulp2(g2, fn, lo, hi, ylim), maxulp2(g3, fn, lo, hi, ylim),
                                   maxulp2(g4, fn, lo, hi, ylim)};
        time_row(b, t, m);
        print_row("pow", t, u, m, "u10");
    }
}

// Portability to older glibc (some cloud VMs): the static libstdc++ built against glibc 2.39 references two functions added
// in 2.36 and 2.38. Defined here over older entry points, so the binary needs only glibc 2.35.
#include <sys/random.h>
extern "C" unsigned long vxb_strtoul_old(const char*, char**, int) __asm__("strtoul");
extern "C" unsigned long __isoc23_strtoul(const char* s, char** end, int base) { return vxb_strtoul_old(s, end, base); }
extern "C" uint32_t arc4random(void) {
    uint32_t v = 0;
    while (getrandom(&v, sizeof v, 0) != sizeof v) {}
    return v;
}
