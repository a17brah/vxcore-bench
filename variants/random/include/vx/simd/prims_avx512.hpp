#pragma once

/// `Prims<abi::Avx512>`: 8 lanes of 64 bits in a 512-bit register, masks in a `k` register.

#include "vx/simd/prims_contract.hpp"

#if VX_HAS_AVX512

#include <immintrin.h>

VX_TARGET_BEGIN
namespace detail {

    template<>
    struct Prims<abi::Avx512> {
        static constexpr std::size_t lanes = 8u;
        static constexpr std::size_t alignment = 64u;
        using f64 = __m512d;
        using i64 = __m512i;
        using mask = __mmask8;
        using idx = __m256i;

        VX_INLINE static f64 zero_f64() noexcept { return _mm512_setzero_pd(); }
        VX_INLINE static i64 zero_i64() noexcept { return _mm512_setzero_si512(); }
        VX_INLINE static f64 splat(double v) noexcept { return _mm512_set1_pd(v); }
        VX_INLINE static i64 splat(std::int64_t v) noexcept { return _mm512_set1_epi64(v); }
        /// One `vbroadcastsd` from memory (see `ConstBits`); zero and all ones need no load. Written as the broadcast
        /// of a vector holding the bits as a `double`, which GCC 14 keeps as that instruction (from the object, or
        /// from a constant it folds the load into): a `set1` of the integer, or of the double through a cast, is
        /// built in a general register.
        template<std::uint64_t C>
        VX_INLINE static i64 splat_const() noexcept {
            if constexpr (C == 0) {
                return _mm512_setzero_si512();
            } else if constexpr (C == ~std::uint64_t{0}) {
                return _mm512_set1_epi64(-1);
            } else {
                return _mm512_castpd_si512(
                    _mm512_broadcastsd_pd(_mm_load_sd(reinterpret_cast<const double*>(&ConstBits<C>::value))));
            }
        }
        VX_INLINE static i64 iota_i64() noexcept { return _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7); }

        VX_INLINE static f64 load(const double* p) noexcept { return _mm512_load_pd(p); }
        VX_INLINE static f64 loadu(const double* p) noexcept { return _mm512_loadu_pd(p); }
        VX_INLINE static i64 load(const std::int64_t* p) noexcept { return _mm512_load_si512(p); }
        VX_INLINE static i64 loadu(const std::int64_t* p) noexcept { return _mm512_loadu_si512(p); }
        VX_INLINE static f64 load_first(const double* p, std::size_t n) noexcept {
            return _mm512_maskz_loadu_pd(mask_first(n), p);
        }
        VX_INLINE static i64 load_first(const std::int64_t* p, std::size_t n) noexcept {
            return _mm512_maskz_loadu_epi64(mask_first(n), p);
        }
        VX_INLINE static void store(double* p, f64 v) noexcept { _mm512_store_pd(p, v); }
        VX_INLINE static void storeu(double* p, f64 v) noexcept { _mm512_storeu_pd(p, v); }
        VX_INLINE static void store(std::int64_t* p, i64 v) noexcept { _mm512_store_si512(p, v); }
        VX_INLINE static void storeu(std::int64_t* p, i64 v) noexcept { _mm512_storeu_si512(p, v); }
        VX_INLINE static void store_first(double* p, std::size_t n, f64 v) noexcept {
            _mm512_mask_storeu_pd(p, mask_first(n), v);
        }
        VX_INLINE static void store_first(std::int64_t* p, std::size_t n, i64 v) noexcept {
            _mm512_mask_storeu_epi64(p, mask_first(n), v);
        }

        VX_INLINE static f64 add(f64 a, f64 b) noexcept { return _mm512_add_pd(a, b); }
        VX_INLINE static f64 sub(f64 a, f64 b) noexcept { return _mm512_sub_pd(a, b); }
        VX_INLINE static f64 mul(f64 a, f64 b) noexcept { return _mm512_mul_pd(a, b); }
        VX_INLINE static f64 div(f64 a, f64 b) noexcept { return _mm512_div_pd(a, b); }
        VX_INLINE static f64 neg(f64 a) noexcept { return _mm512_xor_pd(a, _mm512_set1_pd(-0.0)); }
        VX_INLINE static f64 abs(f64 a) noexcept { return _mm512_andnot_pd(_mm512_set1_pd(-0.0), a); }
        VX_INLINE static f64 min(f64 a, f64 b) noexcept { return _mm512_min_pd(a, b); }
        VX_INLINE static f64 max(f64 a, f64 b) noexcept { return _mm512_max_pd(a, b); }
        VX_INLINE static f64 sqrt(f64 a) noexcept { return _mm512_sqrt_pd(a); }
        VX_INLINE static f64 floor(f64 a) noexcept {
            return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        }
        VX_INLINE static f64 ceil(f64 a) noexcept {
            return _mm512_roundscale_pd(a, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
        }
        VX_INLINE static f64 trunc(f64 a) noexcept {
            return _mm512_roundscale_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        }
        VX_INLINE static f64 round_even(f64 a) noexcept {
            return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        }
        VX_INLINE static f64 fma(f64 a, f64 b, f64 c) noexcept { return _mm512_fmadd_pd(a, b, c); }
        VX_INLINE static f64 fnma(f64 a, f64 b, f64 c) noexcept { return _mm512_fnmadd_pd(a, b, c); }

        /// The pairwise tree: each half as `(x0 + x1) + (x2 + x3)`, then the two halves. Not `_mm512_reduce_add_pd`,
        /// whose tree is a different one.
        VX_INLINE static double reduce_add(f64 a) noexcept {
            return fold4_add(_mm512_castpd512_pd256(a)) + fold4_add(_mm512_extractf64x4_pd(a, 1));
        }
        VX_INLINE static double reduce_min(f64 a) noexcept {
            const double lo = fold4_min(_mm512_castpd512_pd256(a));
            const double hi = fold4_min(_mm512_extractf64x4_pd(a, 1));
            return lo < hi ? lo : hi;
        }
        VX_INLINE static double reduce_max(f64 a) noexcept {
            const double lo = fold4_max(_mm512_castpd512_pd256(a));
            const double hi = fold4_max(_mm512_extractf64x4_pd(a, 1));
            return lo > hi ? lo : hi;
        }

        VX_INLINE static i64 add(i64 a, i64 b) noexcept { return _mm512_add_epi64(a, b); }
        VX_INLINE static i64 sub(i64 a, i64 b) noexcept { return _mm512_sub_epi64(a, b); }
        VX_INLINE static i64 mullo(i64 a, i64 b) noexcept { return _mm512_mullo_epi64(a, b); }
        VX_INLINE static i64 bit_and(i64 a, i64 b) noexcept { return _mm512_and_si512(a, b); }
        VX_INLINE static i64 bit_or(i64 a, i64 b) noexcept { return _mm512_or_si512(a, b); }
        VX_INLINE static i64 bit_xor(i64 a, i64 b) noexcept { return _mm512_xor_si512(a, b); }
        VX_INLINE static i64 bit_andnot(i64 a, i64 b) noexcept { return _mm512_andnot_si512(a, b); }
        VX_INLINE static i64 sll(i64 a, int shift) noexcept {
            return _mm512_slli_epi64(a, static_cast<unsigned>(shift));
        }
        VX_INLINE static i64 srl(i64 a, int shift) noexcept {
            return _mm512_srli_epi64(a, static_cast<unsigned>(shift));
        }

        /// 32-bit lanes: each 64-bit lane is two independent dwords (low, high). Shift counts are 0 to 31.
        VX_INLINE static i64 add32(i64 a, i64 b) noexcept { return _mm512_add_epi32(a, b); }
        VX_INLINE static i64 mullo32(i64 a, i64 b) noexcept { return _mm512_mullo_epi32(a, b); }
        VX_INLINE static i64 mul_wide32(i64 a, i64 b) noexcept { return _mm512_mul_epu32(a, b); }
        VX_INLINE static i64 sll32(i64 a, int shift) noexcept {
            return _mm512_slli_epi32(a, static_cast<unsigned>(shift));
        }
        VX_INLINE static i64 srl32(i64 a, int shift) noexcept {
            return _mm512_srli_epi32(a, static_cast<unsigned>(shift));
        }
        VX_INLINE static i64 bswap32(i64 a) noexcept {
            const __m512i order =
                _mm512_broadcast_i32x4(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
            return _mm512_shuffle_epi8(a, order);
        }
        /// Low dword of `a`, high dword of `b`, in every lane.
        VX_INLINE static i64 blend_high32(i64 a, i64 b) noexcept {
            return _mm512_mask_blend_epi32(__mmask16(0xAAAAu), a, b);
        }

        template<Cmp C>
        VX_INLINE static mask cmp(f64 a, f64 b) noexcept {
            switch (C) {
            case Cmp::eq:
                return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ);
            case Cmp::ne:
                return _mm512_cmp_pd_mask(a, b, _CMP_NEQ_UQ);
            case Cmp::lt:
                return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ);
            case Cmp::le:
                return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ);
            case Cmp::gt:
                return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ);
            case Cmp::ge:
                return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ);
            }
            return 0;
        }
        VX_INLINE static mask cmp_eq(i64 a, i64 b) noexcept { return _mm512_cmpeq_epi64_mask(a, b); }
        VX_INLINE static mask cmp_gt(i64 a, i64 b) noexcept { return _mm512_cmpgt_epi64_mask(a, b); }
        VX_INLINE static f64 blend(mask m, f64 if_true, f64 if_false) noexcept {
            return _mm512_mask_blend_pd(m, if_false, if_true);
        }
        VX_INLINE static i64 blend(mask m, i64 if_true, i64 if_false) noexcept {
            return _mm512_mask_blend_epi64(m, if_false, if_true);
        }
        VX_INLINE static mask mask_none() noexcept { return 0; }
        VX_INLINE static mask mask_first(std::size_t n) noexcept {
            return static_cast<__mmask8>((1u << (n < 8u ? n : 8u)) - 1u);
        }
        VX_INLINE static mask mask_and(mask a, mask b) noexcept { return static_cast<__mmask8>(a & b); }
        VX_INLINE static mask mask_or(mask a, mask b) noexcept { return static_cast<__mmask8>(a | b); }
        VX_INLINE static mask mask_xor(mask a, mask b) noexcept { return static_cast<__mmask8>(a ^ b); }
        VX_INLINE static mask mask_not(mask a) noexcept { return static_cast<__mmask8>(~a); }
        VX_INLINE static unsigned mask_bits(mask m) noexcept { return static_cast<unsigned>(m); }
        VX_INLINE static bool mask_all(mask m) noexcept { return m == 0xFF; }
        VX_INLINE static bool mask_any(mask m) noexcept { return m != 0; }

        VX_INLINE static f64 bitcast_f64(i64 a) noexcept { return _mm512_castsi512_pd(a); }
        VX_INLINE static i64 bitcast_i64(f64 a) noexcept { return _mm512_castpd_si512(a); }
        VX_INLINE static f64 convert_f64(i64 a) noexcept { return _mm512_cvtepi64_pd(a); }
        VX_INLINE static f64 convert_f64(idx a) noexcept { return _mm512_cvtepi32_pd(a); }
        VX_INLINE static idx round_idx(f64 a) noexcept { return _mm512_cvtpd_epi32(a); }
        VX_INLINE static idx trunc_idx(f64 a) noexcept { return _mm512_cvttpd_epi32(a); }
        VX_INLINE static i64 widen_i64(idx a) noexcept { return _mm512_cvtepi32_epi64(a); }

        VX_INLINE static idx idx_splat(int v) noexcept { return _mm256_set1_epi32(v); }
        VX_INLINE static idx idx_add(idx a, idx b) noexcept { return _mm256_add_epi32(a, b); }
        VX_INLINE static idx idx_load(const std::int32_t* p) noexcept {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        }
        VX_INLINE static void idx_store(std::int32_t* out, idx v) noexcept {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), v);
        }
        VX_INLINE static f64 gather(const double* base, idx i) noexcept { return _mm512_i32gather_pd(i, base, 8); }
        VX_INLINE static f64 gather(const double* base, i64 i) noexcept { return _mm512_i64gather_pd(i, base, 8); }
        /// `table[i & 7]` from one register (`vpermpd` reads the low three bits of each index).
        VX_INLINE static f64 lookup8(const double* table, i64 i) noexcept {
            return _mm512_permutexvar_pd(i, _mm512_loadu_pd(table));
        }
        /// `lo[l] = base[k[l]]`, `hi[l] = base[k[l] + 1]`, one 16-byte load per lane.
        VX_INLINE static void gather_adjacent(const double* base, idx k, f64& lo, f64& hi) noexcept {
            alignas(32) std::int32_t kk[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(kk), k);
            const __m256d a0 = _mm256_loadu2_m128d(base + kk[2], base + kk[0]);
            const __m256d a1 = _mm256_loadu2_m128d(base + kk[6], base + kk[4]);
            const __m256d b0 = _mm256_loadu2_m128d(base + kk[3], base + kk[1]);
            const __m256d b1 = _mm256_loadu2_m128d(base + kk[7], base + kk[5]);
            const __m512d r0246 = _mm512_insertf64x4(_mm512_castpd256_pd512(a0), a1, 1);
            const __m512d r1357 = _mm512_insertf64x4(_mm512_castpd256_pd512(b0), b1, 1);
            lo = _mm512_unpacklo_pd(r0246, r1357);
            hi = _mm512_unpackhi_pd(r0246, r1357);
        }
        /// The same for an index of 64-bit lanes (see the AVX2 version).
        VX_INLINE static void gather_adjacent(const double* base, i64 k, f64& lo, f64& hi) noexcept {
            alignas(64) std::int64_t kk[8];
            _mm512_store_si512(kk, k);
            __asm__ volatile("" : "+m"(kk));
            const __m256d a0 = _mm256_loadu2_m128d(base + kk[2], base + kk[0]);
            const __m256d a1 = _mm256_loadu2_m128d(base + kk[6], base + kk[4]);
            const __m256d b0 = _mm256_loadu2_m128d(base + kk[3], base + kk[1]);
            const __m256d b1 = _mm256_loadu2_m128d(base + kk[7], base + kk[5]);
            const __m512d r0246 = _mm512_insertf64x4(_mm512_castpd256_pd512(a0), a1, 1);
            const __m512d r1357 = _mm512_insertf64x4(_mm512_castpd256_pd512(b0), b1, 1);
            lo = _mm512_unpacklo_pd(r0246, r1357);
            hi = _mm512_unpackhi_pd(r0246, r1357);
        }
        /// Writes the lanes selected by `m` to `out[0..n)` in lane order and returns `n`.
        VX_INLINE static unsigned compress_store(double* out, f64 v, mask m) noexcept {
            _mm512_mask_compressstoreu_pd(out, m, v);
            return static_cast<unsigned>(__builtin_popcount(static_cast<unsigned>(m)));
        }
        VX_INLINE static unsigned compress_store(std::int64_t* out, i64 v, mask m) noexcept {
            _mm512_mask_compressstoreu_epi64(out, m, v);
            return static_cast<unsigned>(__builtin_popcount(static_cast<unsigned>(m)));
        }

      private:
        VX_INLINE static double fold4_add(__m256d a) noexcept {
            const __m256d pairs = _mm256_hadd_pd(a, a);
            return _mm_cvtsd_f64(_mm_add_sd(_mm256_castpd256_pd128(pairs), _mm256_extractf128_pd(pairs, 1)));
        }
        VX_INLINE static double fold4_min(__m256d a) noexcept {
            const __m256d m = _mm256_min_pd(a, _mm256_permute_pd(a, 0x5));
            return _mm_cvtsd_f64(_mm_min_sd(_mm256_castpd256_pd128(m), _mm256_extractf128_pd(m, 1)));
        }
        VX_INLINE static double fold4_max(__m256d a) noexcept {
            const __m256d m = _mm256_max_pd(a, _mm256_permute_pd(a, 0x5));
            return _mm_cvtsd_f64(_mm_max_sd(_mm256_castpd256_pd128(m), _mm256_extractf128_pd(m, 1)));
        }
    };

    static_assert(PrimsContract<Prims<abi::Avx512>>);

} // namespace detail
VX_TARGET_END

#endif // VX_HAS_AVX512
