// Cost of the instructions a vxcore kernel is built from, on the machine it runs on: latency (a chain of dependent
// operations) and reciprocal throughput (8 independent chains), in ns and in cycles. The clock is inferred from the
// fma latency, taken as 4 cycles (true from Skylake to Sapphire Rapids and on Zen 2-5), so the cycle columns include
// any AVX-512 frequency drop: they are cycles of the clock the code really runs at.
//
// Build: W=4 with -march=x86-64-v3, W=8 with -march=x86-64-v4 (see package.sh). Run pinned to one core.
// An empty asm with a "+v" constraint after each operation keeps the compiler from folding or hoisting it without
// adding an instruction. "lat" of an operation that does not produce a vector of doubles (compare to mask, movemask)
// is not measured: "-".
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if W == 4
using R = __m256d;
using I = __m256i;
#define PD(x) _mm256_##x##_pd
static R set1(double v) { return _mm256_set1_pd(v); }
static I iset1(long long v) { return _mm256_set1_epi64x(v); }
#elif W == 8
using R = __m512d;
using I = __m512i;
#define PD(x) _mm512_##x##_pd
static R set1(double v) { return _mm512_set1_pd(v); }
static I iset1(long long v) { return _mm512_set1_epi64(v); }
#endif

template<class T> [[gnu::always_inline]] inline void keep(T& v) { __asm__ volatile("" : "+v"(v)); }
template<class T> [[gnu::always_inline]] inline void keep_int(T& v) { __asm__ volatile("" : "+r"(v)); }

constexpr long k_iters = 400000;
using clk = std::chrono::steady_clock;

template<class T, class F> double latency(T x, F f) {
    double best = 1e30;
    for (int rep = 0; rep < 9; ++rep) {
        T a = x;
        auto t0 = clk::now();
        for (long i = 0; i < k_iters; ++i) {
            a = f(a); keep(a); a = f(a); keep(a); a = f(a); keep(a); a = f(a); keep(a);
        }
        auto t1 = clk::now();
        keep(a);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (4.0 * k_iters));
    }
    return best;
}
template<class T, class F> double throughput(T x, F f) {
    double best = 1e30;
    for (int rep = 0; rep < 9; ++rep) {
        T a0 = x, a1 = x, a2 = x, a3 = x, a4 = x, a5 = x, a6 = x, a7 = x;
        auto t0 = clk::now();
        for (long i = 0; i < k_iters; ++i) {
            a0 = f(a0); keep(a0); a1 = f(a1); keep(a1); a2 = f(a2); keep(a2); a3 = f(a3); keep(a3);
            a4 = f(a4); keep(a4); a5 = f(a5); keep(a5); a6 = f(a6); keep(a6); a7 = f(a7); keep(a7);
        }
        auto t1 = clk::now();
        keep(a0); keep(a1); keep(a2); keep(a3); keep(a4); keep(a5); keep(a6); keep(a7);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (8.0 * k_iters));
    }
    return best;
}
// Throughput of an operation whose result is consumed by an integer (compare + movemask / kortest): the input is
// re-materialized by keep() each time, the integer is accumulated.
template<class T, class F> double throughput_int(T x, F f) {
    double best = 1e30;
    for (int rep = 0; rep < 9; ++rep) {
        T a0 = x, a1 = x, a2 = x, a3 = x;
        unsigned s = 0;
        auto t0 = clk::now();
        for (long i = 0; i < k_iters; ++i) {
            keep(a0); s += f(a0); keep(a1); s += f(a1); keep(a2); s += f(a2); keep(a3); s += f(a3);
            keep(a0); s += f(a0); keep(a1); s += f(a1); keep(a2); s += f(a2); keep(a3); s += f(a3);
        }
        auto t1 = clk::now();
        keep_int(s);
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (8.0 * k_iters));
    }
    return best;
}

static double g_ns_per_cycle = 0;
static void row(const char* name, double lat, double thr, const char* note = "") {
    char l[32] = "      -", lc[32] = "     -";
    if (lat > 0) { std::snprintf(l, sizeof l, "%7.3f", lat); std::snprintf(lc, sizeof lc, "%6.2f", lat / g_ns_per_cycle); }
    std::printf("%-34s %s %s   %7.3f %6.2f   %s\n", name, l, lc, thr, thr / g_ns_per_cycle, note);
    std::fflush(stdout);
}

alignas(64) static double g_table[256];

int main() {
    for (int i = 0; i < 256; ++i) g_table[i] = 1.0 + i / 512.0;
    const R one = set1(1.0), c = set1(1.0000001), h = set1(0.9999999), two = set1(2.0);
    const R sign = set1(-0.0);
    const double fma_lat = latency(one, [&](R a) { return PD(fmadd)(a, c, h); });
    g_ns_per_cycle = fma_lat / 4.0;
    std::printf("width %d lanes; clock inferred from fma latency = 4 cycles: %.2f GHz\n", W, 1.0 / g_ns_per_cycle);
    std::printf("%-34s %7s %6s   %7s %6s\n", "operation", "lat ns", "cyc", "thr ns", "cyc");

    row("vaddpd", latency(one, [&](R a) { return PD(add)(a, c); }), throughput(one, [&](R a) { return PD(add)(a, c); }));
    row("vmulpd", latency(one, [&](R a) { return PD(mul)(a, c); }), throughput(one, [&](R a) { return PD(mul)(a, c); }));
    row("vfmadd", fma_lat, throughput(one, [&](R a) { return PD(fmadd)(a, c, h); }));
    row("vdivpd", latency(one, [&](R a) { return PD(div)(a, c); }), throughput(one, [&](R a) { return PD(div)(a, c); }));
    row("vsqrtpd", latency(two, [&](R a) { return PD(sqrt)(a); }), throughput(two, [&](R a) { return PD(sqrt)(a); }));
    row("vminpd", latency(one, [&](R a) { return PD(min)(a, c); }), throughput(one, [&](R a) { return PD(min)(a, c); }));
    row("vandnpd (abs)", latency(one, [&](R a) { return PD(andnot)(sign, a); }),
        throughput(one, [&](R a) { return PD(andnot)(sign, a); }));
    row("vxorpd (neg)", latency(one, [&](R a) { return PD(xor)(sign, a); }),
        throughput(one, [&](R a) { return PD(xor)(sign, a); }));

#if W == 4
    row("vroundpd floor", latency(one, [&](R a) { return _mm256_round_pd(a, 9); }),
        throughput(one, [&](R a) { return _mm256_round_pd(a, 9); }));
    row("vcmppd + vblendvpd (select)", latency(one, [&](R a) { return _mm256_blendv_pd(a, c, _mm256_cmp_pd(a, c, 1)); }),
        throughput(one, [&](R a) { return _mm256_blendv_pd(a, c, _mm256_cmp_pd(a, c, 1)); }));
    row("vblendvpd alone", latency(one, [&](R a) { return _mm256_blendv_pd(a, c, a); }),
        throughput(one, [&](R a) { return _mm256_blendv_pd(a, c, a); }));
    row("vcmppd + vmovmskpd (any_lt)", -1, throughput_int(one, [&](R a) { return (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(a, c, 1)); }));
    row("vcmppd + vtestpd (any_lt)", -1, throughput_int(one, [&](R a) { R m = _mm256_cmp_pd(a, c, 1); return (unsigned)_mm256_testz_pd(m, m); }));
    row("vpcmpgtq + vmovmskpd (int any)", -1, throughput_int(iset1(5), [&](I a) { return (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(a, iset1(3)))); }));
    const I perm = _mm256_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5);
    row("vpermpd imm", latency(one, [&](R a) { return _mm256_permute4x64_pd(a, 0x4e); }),
        throughput(one, [&](R a) { return _mm256_permute4x64_pd(a, 0x4e); }));
    row("vpermd (permutevar8x32)", latency(iset1(1), [&](I a) { return _mm256_permutevar8x32_epi32(a, perm); }),
        throughput(iset1(1), [&](I a) { return _mm256_permutevar8x32_epi32(a, perm); }));
    row("vpermilpd var (in-lane)", latency(one, [&](R a) { return _mm256_permutevar_pd(a, iset1(2)); }),
        throughput(one, [&](R a) { return _mm256_permutevar_pd(a, iset1(2)); }));
    {   // lookup8 as the tree does it on AVX2: two vpermd + vblendv on bit 2 of the index
        const I lo = _mm256_castpd_si256(_mm256_setr_pd(1, 2, 3, 4)), hi = _mm256_castpd_si256(_mm256_setr_pd(5, 6, 7, 8));
        auto l8 = [&](I k) {
            I j = _mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(k, iset1(3)), 1), _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1));
            j = _mm256_shuffle_epi32(j, 0xa0) ; j = _mm256_add_epi32(j, _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1));
            R a = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(lo, j)), b = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(hi, j));
            return _mm256_castpd_si256(_mm256_blendv_pd(a, b, _mm256_castsi256_pd(_mm256_slli_epi64(k, 61))));
        };
        row("lookup8 (2 vpermd + blendv, ~idx math)", -1, throughput(iset1(5), l8));
    }
    {
        const __m128i idx = _mm_setr_epi32(3, 77, 140, 201);
        row("vgatherdpd (4 x 8B)", -1,
            throughput(one, [&](R a) { (void)a; __m128i k = idx; keep(k); return _mm256_i32gather_pd(g_table, k, 8); }));
    }
    row("vpaddq", latency(iset1(1), [&](I a) { return _mm256_add_epi64(a, iset1(3)); }),
        throughput(iset1(1), [&](I a) { return _mm256_add_epi64(a, iset1(3)); }));
    row("vpsllq imm", latency(iset1(1), [&](I a) { return _mm256_slli_epi64(a, 1); }),
        throughput(iset1(1), [&](I a) { return _mm256_slli_epi64(a, 1); }));
    row("vpcmpgtq", latency(iset1(1), [&](I a) { return _mm256_cmpgt_epi64(a, iset1(3)); }),
        throughput(iset1(1), [&](I a) { return _mm256_cmpgt_epi64(a, iset1(3)); }));
    row("vcvtdq2pd (int32 -> double)", -1, throughput(_mm_set1_epi32(7), [&](__m128i a) { R r = _mm256_cvtepi32_pd(a); keep(r); return a; }));
    row("vcvtpd2dq (double -> int32)", -1, throughput(one, [&](R a) { __m128i r = _mm256_cvtpd_epi32(a); keep(r); return a; }));
#elif W == 8
    row("vrndscalepd floor", latency(one, [&](R a) { return _mm512_roundscale_pd(a, 9); }),
        throughput(one, [&](R a) { return _mm512_roundscale_pd(a, 9); }));
    row("vcmppd->k + vblendmpd (select)", latency(one, [&](R a) { return _mm512_mask_blend_pd(_mm512_cmp_pd_mask(a, c, 1), a, c); }),
        throughput(one, [&](R a) { return _mm512_mask_blend_pd(_mm512_cmp_pd_mask(a, c, 1), a, c); }));
    row("vcmppd->k + kortest (any_lt)", -1, throughput_int(one, [&](R a) { return (unsigned)(_mm512_cmp_pd_mask(a, c, 1) != 0); }));
    row("vpcmpgtq->k + kortest (int any)", -1, throughput_int(iset1(5), [&](I a) { return (unsigned)(_mm512_cmpgt_epi64_mask(a, iset1(3)) != 0); }));
    const I perm = _mm512_setr_epi64(1, 0, 3, 2, 5, 4, 7, 6);
    row("vpermpd var (permutexvar, 8 entries)", latency(one, [&](R a) { return _mm512_permutexvar_pd(perm, a); }),
        throughput(one, [&](R a) { return _mm512_permutexvar_pd(perm, a); }));
    const R t2 = set1(3.0);
    row("vpermi2pd / vpermt2pd (16 entries)", latency(one, [&](R a) { return _mm512_permutex2var_pd(a, perm, t2); }),
        throughput(one, [&](R a) { return _mm512_permutex2var_pd(a, perm, t2); }));
    row("vpermilpd var (in-lane)", latency(one, [&](R a) { return _mm512_permutevar_pd(a, iset1(2)); }),
        throughput(one, [&](R a) { return _mm512_permutevar_pd(a, iset1(2)); }));
    {
        const __m256i idx = _mm256_setr_epi32(3, 77, 140, 201, 9, 33, 250, 128);
        row("vgatherdpd (8 x 8B)", -1,
            throughput(one, [&](R a) { (void)a; __m256i k = idx; keep(k); return _mm512_i32gather_pd(k, g_table, 8); }));
    }
    row("vscalefpd", latency(one, [&](R a) { return _mm512_scalef_pd(a, set1(0.0)); }),
        throughput(one, [&](R a) { return _mm512_scalef_pd(a, set1(0.0)); }));
    row("vgetexppd", latency(two, [&](R a) { return _mm512_getexp_pd(a); }),
        throughput(two, [&](R a) { return _mm512_getexp_pd(a); }));
    row("vgetmantpd", latency(two, [&](R a) { return _mm512_getmant_pd(a, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src); }),
        throughput(two, [&](R a) { return _mm512_getmant_pd(a, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src); }));
    row("vfixupimmpd", latency(one, [&](R a) { return _mm512_fixupimm_pd(a, c, iset1(0), 0); }),
        throughput(one, [&](R a) { return _mm512_fixupimm_pd(a, c, iset1(0), 0); }));
    row("vfpclasspd->k + kortest", -1, throughput_int(one, [&](R a) { return (unsigned)(_mm512_fpclass_pd_mask(a, 0x99) != 0); }));
    row("vrcp14pd (reference only: forbidden)", latency(one, [&](R a) { return _mm512_rcp14_pd(a); }),
        throughput(one, [&](R a) { return _mm512_rcp14_pd(a); }));
    row("vpaddq", latency(iset1(1), [&](I a) { return _mm512_add_epi64(a, iset1(3)); }),
        throughput(iset1(1), [&](I a) { return _mm512_add_epi64(a, iset1(3)); }));
    row("vpsllq imm", latency(iset1(1), [&](I a) { return _mm512_slli_epi64(a, 1); }),
        throughput(iset1(1), [&](I a) { return _mm512_slli_epi64(a, 1); }));
    row("vcvtqq2pd (int64 -> double)", latency(iset1(7), [&](I a) { return _mm512_castpd_si512(_mm512_cvtepi64_pd(a)); }),
        throughput(iset1(7), [&](I a) { return _mm512_castpd_si512(_mm512_cvtepi64_pd(a)); }));
    row("vcvtpd2qq (double -> int64)", latency(one, [&](R a) { return _mm512_castsi512_pd(_mm512_cvtpd_epi64(a)); }),
        throughput(one, [&](R a) { return _mm512_castsi512_pd(_mm512_cvtpd_epi64(a)); }));
#endif
    return 0;
}
