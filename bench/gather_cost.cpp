// Gather cost on this CPU: ns per 4- or 8-lane table lookup, by hardware gather and by in-register permutes,
// next to an fma for scale. Each loop runs 8 independent lookups per iteration (throughput, not latency).
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
alignas(64) static double T[128];
template<class F> double ns_per(F f, long iters, int per_iter) {
    double best = 1e9;
    for (int rep = 0; rep < 7; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        f(iters);
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(iters) * per_iter));
    }
    return best;
}
volatile double sink;
#ifndef __AVX512F__
void avx2() {
    __m256i idx[8];
    for (int k = 0; k < 8; ++k) idx[k] = _mm256_setr_epi64x((k * 37) & 127, (k * 53 + 1) & 127, (k * 11 + 2) & 127, (k * 97 + 3) & 127);
    const __m256i mask = _mm256_set1_epi64x(127), step = _mm256_set1_epi64x(1);
    double g = ns_per([&](long n) {
        __m256d acc = _mm256_setzero_pd();
        for (long i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) {
                idx[k] = _mm256_and_si256(_mm256_add_epi64(idx[k], step), mask);
                acc = _mm256_add_pd(acc, _mm256_i64gather_pd(T, idx[k], 8));
            }
        sink = _mm256_cvtsd_f64(acc);
    }, 200000, 8);
    // 16-entry table in 4 registers: 4 vpermpd-style selections + blends (vpermilpd within lanes after a 2-bit select).
    const __m256d t0 = _mm256_load_pd(T), t1 = _mm256_load_pd(T + 4), t2 = _mm256_load_pd(T + 8), t3 = _mm256_load_pd(T + 12);
    double p = ns_per([&](long n) {
        __m256d acc = _mm256_setzero_pd();
        __m256i j[8];
        for (int k = 0; k < 8; ++k) j[k] = idx[k];
        const __m256i m15 = _mm256_set1_epi64x(15);
        for (long i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) {
                j[k] = _mm256_and_si256(_mm256_add_epi64(j[k], step), m15);
                const __m256i lo2 = _mm256_and_si256(j[k], _mm256_set1_epi64x(3));
                const __m256i perm = _mm256_shuffle_epi32(_mm256_add_epi64(lo2, lo2), 0xA0); // dword index pairs
                const __m256i pidx = _mm256_or_si256(_mm256_slli_epi64(_mm256_add_epi64(lo2, lo2), 32),
                                                     _mm256_add_epi64(lo2, lo2));
                const __m256i pi = _mm256_add_epi32(pidx, _mm256_set_epi32(1, 0, 1, 0, 1, 0, 1, 0));
                (void)perm;
                auto sel = [&](__m256d t) {
                    return _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(t), pi));
                };
                const __m256d a = sel(t0), b = sel(t1), c = sel(t2), d = sel(t3);
                const __m256i hi = _mm256_slli_epi64(j[k], 61);       // bit 2 -> sign bit
                const __m256i hi2 = _mm256_slli_epi64(j[k], 60);      // bit 3 -> sign bit
                const __m256d ab = _mm256_blendv_pd(a, b, _mm256_castsi256_pd(hi));
                const __m256d cd = _mm256_blendv_pd(c, d, _mm256_castsi256_pd(hi));
                acc = _mm256_add_pd(acc, _mm256_blendv_pd(ab, cd, _mm256_castsi256_pd(hi2)));
            }
        sink = _mm256_cvtsd_f64(acc);
    }, 200000, 8);
    double f = ns_per([&](long n) {
        __m256d a[8];
        for (int k = 0; k < 8; ++k) a[k] = _mm256_set1_pd(1.0 + k);
        const __m256d m = _mm256_set1_pd(0.999), c = _mm256_set1_pd(1e-3);
        for (long i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) a[k] = _mm256_fmadd_pd(a[k], m, c);
        __m256d s = a[0];
        for (int k = 1; k < 8; ++k) s = _mm256_add_pd(s, a[k]);
        sink = _mm256_cvtsd_f64(s);
    }, 200000, 8);
    std::printf("AVX2 (4 lanes):    gather %.3f ns   16-entry in registers %.3f ns   fma %.3f ns   gather/fma %.1fx\n", g, p, f, g / f);
}
#endif
#ifdef __AVX512F__
void avx512() {
    __m512i idx[8];
    for (int k = 0; k < 8; ++k) idx[k] = _mm512_set_epi64(k * 7 & 127, k * 9 & 127, k * 3 & 127, k * 5 & 127, k * 37 & 127, (k * 53 + 1) & 127, (k * 11 + 2) & 127, (k * 97 + 3) & 127);
    const __m512i mask = _mm512_set1_epi64(127), step = _mm512_set1_epi64(1);
    double g = ns_per([&](long n) {
        __m512d acc = _mm512_setzero_pd();
        for (long i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) {
                idx[k] = _mm512_and_si512(_mm512_add_epi64(idx[k], step), mask);
                acc = _mm512_add_pd(acc, _mm512_i64gather_pd(idx[k], T, 8));
            }
        sink = _mm512_reduce_add_pd(acc);
    }, 200000, 8);
    const __m512d t0 = _mm512_load_pd(T), t1 = _mm512_load_pd(T + 8);
    double p = ns_per([&](long n) {
        __m512d acc = _mm512_setzero_pd();
        __m512i j[8];
        for (int k = 0; k < 8; ++k) j[k] = idx[k];
        const __m512i m15 = _mm512_set1_epi64(15);
        for (long i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) {
                j[k] = _mm512_and_si512(_mm512_add_epi64(j[k], step), m15);
                acc = _mm512_add_pd(acc, _mm512_permutex2var_pd(t0, j[k], t1));   // 16-entry table, one instruction
            }
        sink = _mm512_reduce_add_pd(acc);
    }, 200000, 8);
    double f = ns_per([&](long n) {
        __m512d a[8];
        for (int k = 0; k < 8; ++k) a[k] = _mm512_set1_pd(1.0 + k);
        const __m512d m = _mm512_set1_pd(0.999), c = _mm512_set1_pd(1e-3);
        for (long i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) a[k] = _mm512_fmadd_pd(a[k], m, c);
        __m512d s = a[0];
        for (int k = 1; k < 8; ++k) s = _mm512_add_pd(s, a[k]);
        sink = _mm512_reduce_add_pd(s);
    }, 200000, 8);
    std::printf("AVX-512 (8 lanes): gather %.3f ns   16-entry vpermi2pd %.3f ns   fma %.3f ns   gather/fma %.1fx\n", g, p, f, g / f);
}
#endif
int main() {
    for (int i = 0; i < 128; ++i) T[i] = 1.0 + i * 1e-3;
#ifdef __AVX512F__
    avx512();
#else
    avx2();
#endif
}
