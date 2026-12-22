#pragma once

/// `Prims<abi::Avx2>`: 4 lanes of 64 bits in a 256-bit register. No operation here goes through memory lane by lane;
/// what AVX2 lacks (64-bit multiply, int64 to double) is built from 32-bit instructions.

#include "vx/simd/prims_contract.hpp"

#if VX_HAS_AVX2

#include <immintrin.h>

VX_TARGET_BEGIN
namespace detail {

    /// `permutevar8x32` indices that move the set lanes of a 4-lane mask (as int32 pairs) to the front, in lane order.
    struct LeftPackTable {
        alignas(32) std::int32_t idx[16][8];

        constexpr LeftPackTable() : idx{} {
            for (int m = 0; m < 16; ++m) {
                for (int k = 0; k < 4; ++k) {
                    idx[m][2 * k] = 0;
                    idx[m][2 * k + 1] = 1;
                }
                int j = 0;
                for (int l = 0; l < 4; ++l) {
                    if ((m >> l) & 1) {
                        idx[m][2 * j] = 2 * l;
                        idx[m][2 * j + 1] = 2 * l + 1;
                        ++j;
                    }
                }
            }
        }
    };

    inline constexpr LeftPackTable k_left_pack{};

    /// `_mm256_set1_epi64x(C)` for a compile-time `C`, as one `vbroadcastsd` from the 8-byte object `ConstBits<C>`
    /// (see there for why the plain `set1` is two uops on port 5). Zero and all ones need no load.
    template<std::uint64_t C>
    VX_INLINE __m256i splat_const_256() noexcept {
        if constexpr (C == 0) {
            return _mm256_setzero_si256();
        } else if constexpr (C == ~std::uint64_t{0}) {
            return _mm256_set1_epi64x(-1);
        } else {
            return _mm256_castpd_si256(_mm256_broadcast_sd(reinterpret_cast<const double*>(&ConstBits<C>::value)));
        }
    }

    template<>
    struct Prims<abi::Avx2> {
        static constexpr std::size_t lanes = 4u;
        static constexpr std::size_t alignment = 32u;
        using f64 = __m256d;
        using i64 = __m256i;
        using mask = __m256d;
        using idx = __m128i;

        VX_INLINE static f64 zero_f64() noexcept { return _mm256_setzero_pd(); }
        VX_INLINE static i64 zero_i64() noexcept { return _mm256_setzero_si256(); }
        VX_INLINE static f64 splat(double v) noexcept { return _mm256_set1_pd(v); }
        VX_INLINE static i64 splat(std::int64_t v) noexcept { return _mm256_set1_epi64x(v); }
        template<std::uint64_t C>
        VX_INLINE static i64 splat_const() noexcept {
            return splat_const_256<C>();
        }
        VX_INLINE static i64 iota_i64() noexcept { return _mm256_setr_epi64x(0, 1, 2, 3); }

        VX_INLINE static f64 load(const double* p) noexcept { return _mm256_load_pd(p); }
        VX_INLINE static f64 loadu(const double* p) noexcept { return _mm256_loadu_pd(p); }
        VX_INLINE static i64 load(const std::int64_t* p) noexcept {
            return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
        }
        VX_INLINE static i64 loadu(const std::int64_t* p) noexcept {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        }
        VX_INLINE static f64 load_first(const double* p, std::size_t n) noexcept {
            return _mm256_maskload_pd(p, first_i(n));
        }
        VX_INLINE static i64 load_first(const std::int64_t* p, std::size_t n) noexcept {
            return _mm256_maskload_epi64(reinterpret_cast<const long long*>(p), first_i(n));
        }
        VX_INLINE static void store(double* p, f64 v) noexcept { _mm256_store_pd(p, v); }
        VX_INLINE static void storeu(double* p, f64 v) noexcept { _mm256_storeu_pd(p, v); }
        VX_INLINE static void store(std::int64_t* p, i64 v) noexcept {
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), v);
        }
        VX_INLINE static void storeu(std::int64_t* p, i64 v) noexcept {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
        }
        VX_INLINE static void store_first(double* p, std::size_t n, f64 v) noexcept {
            _mm256_maskstore_pd(p, first_i(n), v);
        }
        VX_INLINE static void store_first(std::int64_t* p, std::size_t n, i64 v) noexcept {
            _mm256_maskstore_epi64(reinterpret_cast<long long*>(p), first_i(n), v);
        }

        VX_INLINE static f64 add(f64 a, f64 b) noexcept { return _mm256_add_pd(a, b); }
        VX_INLINE static f64 sub(f64 a, f64 b) noexcept { return _mm256_sub_pd(a, b); }
        VX_INLINE static f64 mul(f64 a, f64 b) noexcept { return _mm256_mul_pd(a, b); }
        VX_INLINE static f64 div(f64 a, f64 b) noexcept { return _mm256_div_pd(a, b); }
        VX_INLINE static f64 neg(f64 a) noexcept { return _mm256_xor_pd(a, _mm256_set1_pd(-0.0)); }
        VX_INLINE static f64 abs(f64 a) noexcept { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); }
        /// `vminpd(a, b)` is `a < b ? a : b`.
        VX_INLINE static f64 min(f64 a, f64 b) noexcept { return _mm256_min_pd(a, b); }
        VX_INLINE static f64 max(f64 a, f64 b) noexcept { return _mm256_max_pd(a, b); }
        VX_INLINE static f64 sqrt(f64 a) noexcept { return _mm256_sqrt_pd(a); }
        VX_INLINE static f64 floor(f64 a) noexcept { return _mm256_floor_pd(a); }
        VX_INLINE static f64 ceil(f64 a) noexcept { return _mm256_ceil_pd(a); }
        VX_INLINE static f64 trunc(f64 a) noexcept {
            return _mm256_round_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        }
        VX_INLINE static f64 round_even(f64 a) noexcept {
            return _mm256_round_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        }
        VX_INLINE static f64 fma(f64 a, f64 b, f64 c) noexcept { return _mm256_fmadd_pd(a, b, c); }
        VX_INLINE static f64 fnma(f64 a, f64 b, f64 c) noexcept { return _mm256_fnmadd_pd(a, b, c); }

        /// `(x0 + x1) + (x2 + x3)`.
        VX_INLINE static double reduce_add(f64 a) noexcept {
            const __m256d pairs = _mm256_hadd_pd(a, a); // [x0+x1, x0+x1, x2+x3, x2+x3]
            return _mm_cvtsd_f64(_mm_add_sd(_mm256_castpd256_pd128(pairs), _mm256_extractf128_pd(pairs, 1)));
        }
        /// `min(min(x0, x1), min(x2, x3))` with `min(a, b) = a < b ? a : b`.
        VX_INLINE static double reduce_min(f64 a) noexcept {
            const __m256d m = _mm256_min_pd(a, _mm256_permute_pd(a, 0x5)); // lane 0: min(x0, x1); lane 2: min(x2, x3)
            return _mm_cvtsd_f64(_mm_min_sd(_mm256_castpd256_pd128(m), _mm256_extractf128_pd(m, 1)));
        }
        VX_INLINE static double reduce_max(f64 a) noexcept {
            const __m256d m = _mm256_max_pd(a, _mm256_permute_pd(a, 0x5));
            return _mm_cvtsd_f64(_mm_max_sd(_mm256_castpd256_pd128(m), _mm256_extractf128_pd(m, 1)));
        }

        VX_INLINE static i64 add(i64 a, i64 b) noexcept { return _mm256_add_epi64(a, b); }
        VX_INLINE static i64 sub(i64 a, i64 b) noexcept { return _mm256_sub_epi64(a, b); }
        /// Low 64 bits of the product, from three 32x32 multiplies.
        VX_INLINE static i64 mullo(i64 a, i64 b) noexcept {
            const __m256i lo = _mm256_mul_epu32(a, b);
            const __m256i cross = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b),
                                                   _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32)));
            return _mm256_add_epi64(lo, _mm256_slli_epi64(cross, 32));
        }
        VX_INLINE static i64 bit_and(i64 a, i64 b) noexcept { return _mm256_and_si256(a, b); }
        VX_INLINE static i64 bit_or(i64 a, i64 b) noexcept { return _mm256_or_si256(a, b); }
        VX_INLINE static i64 bit_xor(i64 a, i64 b) noexcept { return _mm256_xor_si256(a, b); }
        VX_INLINE static i64 bit_andnot(i64 a, i64 b) noexcept { return _mm256_andnot_si256(a, b); }
        VX_INLINE static i64 sll(i64 a, int shift) noexcept { return _mm256_slli_epi64(a, shift); }
        VX_INLINE static i64 srl(i64 a, int shift) noexcept { return _mm256_srli_epi64(a, shift); }

        /// 32-bit lanes: each 64-bit lane is two independent dwords (low, high). Shift counts are 0 to 31.
        VX_INLINE static i64 add32(i64 a, i64 b) noexcept { return _mm256_add_epi32(a, b); }
        VX_INLINE static i64 mullo32(i64 a, i64 b) noexcept { return _mm256_mullo_epi32(a, b); }
        VX_INLINE static i64 sll32(i64 a, int shift) noexcept { return _mm256_slli_epi32(a, shift); }
        VX_INLINE static i64 srl32(i64 a, int shift) noexcept { return _mm256_srli_epi32(a, shift); }
        VX_INLINE static i64 bswap32(i64 a) noexcept {
            const __m256i order = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7,
                                                   6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
            return _mm256_shuffle_epi8(a, order);
        }
        /// Low dword of `a`, high dword of `b`, in every lane.
        VX_INLINE static i64 blend_high32(i64 a, i64 b) noexcept { return _mm256_blend_epi32(a, b, 0xAA); }

        template<Cmp C>
        VX_INLINE static mask cmp(f64 a, f64 b) noexcept {
            switch (C) {
            case Cmp::eq:
                return _mm256_cmp_pd(a, b, _CMP_EQ_OQ);
            case Cmp::ne:
                return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ);
            case Cmp::lt:
                return _mm256_cmp_pd(a, b, _CMP_LT_OQ);
            case Cmp::le:
                return _mm256_cmp_pd(a, b, _CMP_LE_OQ);
            case Cmp::gt:
                return _mm256_cmp_pd(a, b, _CMP_GT_OQ);
            case Cmp::ge:
                return _mm256_cmp_pd(a, b, _CMP_GE_OQ);
            }
            return _mm256_setzero_pd();
        }
        VX_INLINE static mask cmp_eq(i64 a, i64 b) noexcept { return _mm256_castsi256_pd(_mm256_cmpeq_epi64(a, b)); }
        VX_INLINE static mask cmp_gt(i64 a, i64 b) noexcept { return _mm256_castsi256_pd(_mm256_cmpgt_epi64(a, b)); }
        /// True when `v` is, at compile time, a vector of +0.0 in every lane (after inlining; false at -O0).
        VX_INLINE static bool is_zero_constant(f64 v) noexcept {
            const auto bits = reinterpret_cast<__v4du>(v);
            const unsigned long long any = bits[0] | bits[1] | bits[2] | bits[3];
            return __builtin_constant_p(any) && any == 0;
        }
        /// `m` is all ones or all zeros in every lane (a comparison, or a mask operation on comparisons).
        /// Two forms, chosen at compile time. A side that is the constant +0.0 (`select(a < b, x, 0.0)`: a flag, a
        /// masked-out term) makes it one `vandpd` or `vandnpd`, which the optimizer cannot do with an instruction it
        /// does not see into. Every other select is `vblendvpd` through an `asm` statement: written as the intrinsic,
        /// GCC folds it into a vector select on the sign bits of `m` and, wherever the mask feeds more than one select
        /// or a side is constant, emits `vpxor` + `vpcmpgtq` (port 5, three cycles of latency) to rebuild a mask that
        /// is already one; and the and/andnot/or spelling costs three uops where `vblendvpd` costs two (Skylake-X,
        /// Cascade Lake) or one (Zen). [measured] Cascade Lake, normal_cdf: the intrinsic and the and/andnot/or form
        /// are 15% slower than `vblendvpd` (paired rounds, p10..p90 0.78..0.95); Raptor Lake, the zero-side form: asin
        /// -7%, atan -8%, asinh -5% against the `vblendvpd`-only version. The true side may be a memory operand.
        VX_INLINE static f64 blend(mask m, f64 if_true, f64 if_false) noexcept {
            if (is_zero_constant(if_true) || is_zero_constant(if_false)) {
                return _mm256_or_pd(_mm256_and_pd(m, if_true), _mm256_andnot_pd(m, if_false));
            }
            f64 r;
            __asm__("vblendvpd %3, %2, %1, %0" : "=x"(r) : "x"(if_false), "xm"(if_true), "x"(m));
            return r;
        }
        VX_INLINE static i64 blend(mask m, i64 if_true, i64 if_false) noexcept {
            return _mm256_castpd_si256(blend(m, _mm256_castsi256_pd(if_true), _mm256_castsi256_pd(if_false)));
        }
        VX_INLINE static mask mask_none() noexcept { return _mm256_setzero_pd(); }
        VX_INLINE static mask mask_first(std::size_t n) noexcept { return _mm256_castsi256_pd(first_i(n)); }
        VX_INLINE static mask mask_and(mask a, mask b) noexcept { return _mm256_and_pd(a, b); }
        VX_INLINE static mask mask_or(mask a, mask b) noexcept { return _mm256_or_pd(a, b); }
        VX_INLINE static mask mask_xor(mask a, mask b) noexcept { return _mm256_xor_pd(a, b); }
        VX_INLINE static mask mask_not(mask a) noexcept {
            return _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
        }
        VX_INLINE static unsigned mask_bits(mask m) noexcept { return static_cast<unsigned>(_mm256_movemask_pd(m)); }
        VX_INLINE static bool mask_all(mask m) noexcept { return _mm256_movemask_pd(m) == 0xF; }
        VX_INLINE static bool mask_any(mask m) noexcept { return _mm256_movemask_pd(m) != 0; }

        VX_INLINE static f64 bitcast_f64(i64 a) noexcept { return _mm256_castsi256_pd(a); }
        VX_INLINE static i64 bitcast_i64(f64 a) noexcept { return _mm256_castpd_si256(a); }
        /// int64 to double, exact for every value: `x = hi * 2^32 + lo` with `hi` the signed high half and `lo` the
        /// unsigned low half. Both halves convert exactly and `hi * 2^32` is exact, so the single addition rounds
        /// the true value once, as the scalar conversion does.
        VX_INLINE static f64 convert_f64(i64 a) noexcept {
            const __m128i hi32 =
                _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(a, _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7)));
            const __m256d hi = _mm256_cvtepi32_pd(hi32);
            const __m256i lo_bits = _mm256_or_si256(_mm256_and_si256(a, splat_const_256<0xFFFFFFFFULL>()),
                                                    splat_const_256<0x4330000000000000ULL>()); // 2^52 + lo
            const __m256d lo = _mm256_sub_pd(_mm256_castsi256_pd(lo_bits), _mm256_set1_pd(4503599627370496.0));
            return _mm256_add_pd(_mm256_mul_pd(hi, _mm256_set1_pd(4294967296.0)), lo);
        }
        VX_INLINE static f64 convert_f64(idx a) noexcept { return _mm256_cvtepi32_pd(a); }
        VX_INLINE static idx round_idx(f64 a) noexcept { return _mm256_cvtpd_epi32(a); }
        VX_INLINE static idx trunc_idx(f64 a) noexcept { return _mm256_cvttpd_epi32(a); }
        VX_INLINE static i64 widen_i64(idx a) noexcept { return _mm256_cvtepi32_epi64(a); }

        VX_INLINE static idx idx_splat(int v) noexcept { return _mm_set1_epi32(v); }
        VX_INLINE static idx idx_add(idx a, idx b) noexcept { return _mm_add_epi32(a, b); }
        VX_INLINE static idx idx_load(const std::int32_t* p) noexcept {
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        }
        VX_INLINE static void idx_store(std::int32_t* out, idx v) noexcept {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), v);
        }
        VX_INLINE static f64 gather(const double* base, idx i) noexcept { return _mm256_i32gather_pd(base, i, 8); }
        VX_INLINE static f64 gather(const double* base, i64 i) noexcept { return _mm256_i64gather_pd(base, i, 8); }
        /// `table[i & 7]` from registers, no gather. The table is split into the eight low dwords and the eight high
        /// dwords of its entries (shuffles of constants: the optimizer folds them, or hoists them out of a loop), and
        /// two `vpermd` pick the entry's low and high dword in every lane, by the same index: `vpermd` reads the low
        /// three bits of a dword index, so no mask is needed, and the low dword of each lane's index, copied to the
        /// high one, serves both halves. A blend of the two results puts the halves together: shuffle, permute, blend,
        /// five cycles.
        VX_INLINE static f64 lookup8(const double* table, i64 i) noexcept {
            const __m256 ta = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(table)));
            const __m256 tb = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(table + 4)));
            // Per 128-bit lane (e0 e1 | e2 e3) and (e4 e5 | e6 e7) as dwords: the even dwords are the low halves.
            const __m256i lows = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(ta, tb, 0x88)), 0xD8);
            const __m256i highs = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(ta, tb, 0xDD)), 0xD8);
            const __m256i idx = _mm256_shuffle_epi32(i, _MM_SHUFFLE(2, 2, 0, 0));
            const __m256i lo = _mm256_permutevar8x32_epi32(lows, idx);
            const __m256i hi = _mm256_permutevar8x32_epi32(highs, idx);
            return _mm256_castsi256_pd(_mm256_blend_epi32(lo, hi, 0xAA));
        }
        /// `lo[l] = base[k[l]]`, `hi[l] = base[k[l] + 1]`, one 16-byte load per lane.
        VX_INLINE static void gather_adjacent(const double* base, idx k, f64& lo, f64& hi) noexcept {
            alignas(16) std::int32_t kk[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(kk), k);
            const __m256d r02 = _mm256_loadu2_m128d(base + kk[2], base + kk[0]);
            const __m256d r13 = _mm256_loadu2_m128d(base + kk[3], base + kk[1]);
            lo = _mm256_unpacklo_pd(r02, r13);
            hi = _mm256_unpackhi_pd(r02, r13);
        }
        /// The same for an index of 64-bit lanes (the bits of an integer computation: no narrowing to int32). The empty
        /// asm keeps the optimizer from turning the store and the scalar reloads into `vpextrq`, which costs two uops
        /// on the ports of the fma; loads of the stored indices cost none.
        VX_INLINE static void gather_adjacent(const double* base, i64 k, f64& lo, f64& hi) noexcept {
            alignas(32) std::int64_t kk[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(kk), k);
            __asm__ volatile("" : "+m"(kk));
            const __m256d r02 = _mm256_loadu2_m128d(base + kk[2], base + kk[0]);
            const __m256d r13 = _mm256_loadu2_m128d(base + kk[3], base + kk[1]);
            lo = _mm256_unpacklo_pd(r02, r13);
            hi = _mm256_unpackhi_pd(r02, r13);
        }

        /// Lane `j` of output `i` is lane `i` of input `j`.
        VX_INLINE static void transpose4(f64& a, f64& b, f64& c, f64& d) noexcept {
            const f64 t0 = _mm256_unpacklo_pd(a, b), t1 = _mm256_unpackhi_pd(a, b);
            const f64 t2 = _mm256_unpacklo_pd(c, d), t3 = _mm256_unpackhi_pd(c, d);
            a = _mm256_permute2f128_pd(t0, t2, 0x20);
            b = _mm256_permute2f128_pd(t1, t3, 0x20);
            c = _mm256_permute2f128_pd(t0, t2, 0x31);
            d = _mm256_permute2f128_pd(t1, t3, 0x31);
        }
        VX_INLINE static void transpose4(i64& a, i64& b, i64& c, i64& d) noexcept {
            const i64 t0 = _mm256_unpacklo_epi64(a, b), t1 = _mm256_unpackhi_epi64(a, b);
            const i64 t2 = _mm256_unpacklo_epi64(c, d), t3 = _mm256_unpackhi_epi64(c, d);
            a = _mm256_permute2x128_si256(t0, t2, 0x20);
            b = _mm256_permute2x128_si256(t1, t3, 0x20);
            c = _mm256_permute2x128_si256(t0, t2, 0x31);
            d = _mm256_permute2x128_si256(t1, t3, 0x31);
        }

        /// Writes the lanes selected by `m` to `out[0..n)` in lane order and returns `n`; `out[n..lanes)` is
        /// overwritten with unspecified values.
        VX_INLINE static unsigned compress_store(double* out, f64 v, mask m) noexcept {
            const unsigned bits = mask_bits(m);
            const __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i*>(k_left_pack.idx[bits]));
            _mm256_storeu_pd(out, _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(v), perm)));
            return static_cast<unsigned>(__builtin_popcount(bits));
        }
        VX_INLINE static unsigned compress_store(std::int64_t* out, i64 v, mask m) noexcept {
            const unsigned bits = mask_bits(m);
            const __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i*>(k_left_pack.idx[bits]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permutevar8x32_epi32(v, perm));
            return static_cast<unsigned>(__builtin_popcount(bits));
        }

      private:
        /// All ones in lanes `0..n-1`, zero above.
        VX_INLINE static __m256i first_i(std::size_t n) noexcept {
            return _mm256_cmpgt_epi64(_mm256_set1_epi64x(static_cast<long long>(n)), _mm256_setr_epi64x(0, 1, 2, 3));
        }
    };

    static_assert(PrimsContract<Prims<abi::Avx2>>);

} // namespace detail
VX_TARGET_END

#endif // VX_HAS_AVX2
