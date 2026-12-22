#pragma once

/// `Prims<abi::Scalar>`: one lane, plain values. This is the definition the vector ABIs are tested against.

#include "vx/simd/prims_contract.hpp"

#include <bit>
#include <cmath>
#include <emmintrin.h>

VX_TARGET_BEGIN
namespace detail {

    template<>
    struct Prims<abi::Scalar> {
        static constexpr std::size_t lanes = 1u;
        static constexpr std::size_t alignment = alignof(double);
        using f64 = double;
        using i64 = std::int64_t;
        using mask = bool;
        using idx = std::int32_t;

        using u64 = std::uint64_t;

        VX_INLINE static constexpr f64 zero_f64() noexcept { return 0.0; }
        VX_INLINE static constexpr i64 zero_i64() noexcept { return 0; }
        VX_INLINE static constexpr f64 splat(double v) noexcept { return v; }
        VX_INLINE static constexpr i64 splat(std::int64_t v) noexcept { return v; }
        template<std::uint64_t C>
        VX_INLINE static constexpr i64 splat_const() noexcept {
            return static_cast<std::int64_t>(C);
        }
        VX_INLINE static constexpr i64 iota_i64() noexcept { return 0; }

        VX_INLINE static f64 load(const double* p) noexcept { return *p; }
        VX_INLINE static f64 loadu(const double* p) noexcept { return *p; }
        VX_INLINE static i64 load(const std::int64_t* p) noexcept { return *p; }
        VX_INLINE static i64 loadu(const std::int64_t* p) noexcept { return *p; }
        VX_INLINE static f64 load_first(const double* p, std::size_t n) noexcept { return n != 0 ? *p : 0.0; }
        VX_INLINE static i64 load_first(const std::int64_t* p, std::size_t n) noexcept { return n != 0 ? *p : 0; }
        VX_INLINE static void store(double* p, f64 v) noexcept { *p = v; }
        VX_INLINE static void storeu(double* p, f64 v) noexcept { *p = v; }
        VX_INLINE static void store(std::int64_t* p, i64 v) noexcept { *p = v; }
        VX_INLINE static void storeu(std::int64_t* p, i64 v) noexcept { *p = v; }
        VX_INLINE static void store_first(double* p, std::size_t n, f64 v) noexcept {
            if (n != 0) {
                *p = v;
            }
        }
        VX_INLINE static void store_first(std::int64_t* p, std::size_t n, i64 v) noexcept {
            if (n != 0) {
                *p = v;
            }
        }

        VX_INLINE static constexpr f64 add(f64 a, f64 b) noexcept { return a + b; }
        VX_INLINE static constexpr f64 sub(f64 a, f64 b) noexcept { return a - b; }
        VX_INLINE static constexpr f64 mul(f64 a, f64 b) noexcept { return a * b; }
        VX_INLINE static constexpr f64 div(f64 a, f64 b) noexcept { return a / b; }
        VX_INLINE static constexpr f64 neg(f64 a) noexcept {
            return std::bit_cast<double>(std::bit_cast<u64>(a) ^ 0x8000000000000000ULL);
        }
        VX_INLINE static constexpr f64 abs(f64 a) noexcept {
            return std::bit_cast<double>(std::bit_cast<u64>(a) & 0x7FFFFFFFFFFFFFFFULL);
        }
        VX_INLINE static constexpr f64 min(f64 a, f64 b) noexcept { return a < b ? a : b; }
        VX_INLINE static constexpr f64 max(f64 a, f64 b) noexcept { return a > b ? a : b; }
        VX_INLINE static f64 sqrt(f64 a) noexcept { return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_set_sd(a), _mm_set_sd(a))); }
        VX_INLINE static f64 floor(f64 a) noexcept { return __builtin_floor(a); }
        VX_INLINE static f64 ceil(f64 a) noexcept { return __builtin_ceil(a); }
        VX_INLINE static f64 trunc(f64 a) noexcept { return __builtin_trunc(a); }
        /// Nearest, ties to even, in the default rounding mode.
        VX_INLINE static f64 round_even(f64 a) noexcept { return __builtin_nearbyint(a); }
        /// One rounding. Without the FMA instruction (target `scalar`) this is the library's exact `fma`.
        VX_INLINE static f64 fma(f64 a, f64 b, f64 c) noexcept { return __builtin_fma(a, b, c); }
        VX_INLINE static f64 fnma(f64 a, f64 b, f64 c) noexcept { return __builtin_fma(-a, b, c); }
        VX_INLINE static constexpr double reduce_add(f64 a) noexcept { return a; }
        VX_INLINE static constexpr double reduce_min(f64 a) noexcept { return a; }
        VX_INLINE static constexpr double reduce_max(f64 a) noexcept { return a; }

        VX_INLINE static constexpr i64 add(i64 a, i64 b) noexcept {
            return static_cast<i64>(static_cast<u64>(a) + static_cast<u64>(b));
        }
        VX_INLINE static constexpr i64 sub(i64 a, i64 b) noexcept {
            return static_cast<i64>(static_cast<u64>(a) - static_cast<u64>(b));
        }
        VX_INLINE static constexpr i64 mullo(i64 a, i64 b) noexcept {
            return static_cast<i64>(static_cast<u64>(a) * static_cast<u64>(b));
        }
        VX_INLINE static constexpr i64 bit_and(i64 a, i64 b) noexcept { return a & b; }
        VX_INLINE static constexpr i64 bit_or(i64 a, i64 b) noexcept { return a | b; }
        VX_INLINE static constexpr i64 bit_xor(i64 a, i64 b) noexcept { return a ^ b; }
        /// `~a & b`.
        VX_INLINE static constexpr i64 bit_andnot(i64 a, i64 b) noexcept { return ~a & b; }
        /// Shift counts are 0 to 63.
        VX_INLINE static constexpr i64 sll(i64 a, int shift) noexcept {
            return static_cast<i64>(static_cast<u64>(a) << shift);
        }
        VX_INLINE static constexpr i64 srl(i64 a, int shift) noexcept {
            return static_cast<i64>(static_cast<u64>(a) >> shift);
        }

        /// 32-bit lanes: each 64-bit lane is two independent dwords (low, high). Shift counts are 0 to 31.
        VX_INLINE static constexpr i64 add32(i64 a, i64 b) noexcept {
            return pack32(low32(a) + low32(b), high32(a) + high32(b));
        }
        VX_INLINE static constexpr i64 mullo32(i64 a, i64 b) noexcept {
            return pack32(static_cast<std::uint32_t>(low32(a) * low32(b)),
                          static_cast<std::uint32_t>(high32(a) * high32(b)));
        }
        /// The 64-bit product of the low dwords.
        VX_INLINE static constexpr i64 mul_wide32(i64 a, i64 b) noexcept {
            return static_cast<i64>(static_cast<u64>(low32(a)) * static_cast<u64>(low32(b)));
        }
        VX_INLINE static constexpr i64 sll32(i64 a, int shift) noexcept {
            return pack32(static_cast<std::uint32_t>(low32(a) << shift),
                          static_cast<std::uint32_t>(high32(a) << shift));
        }
        VX_INLINE static constexpr i64 srl32(i64 a, int shift) noexcept {
            return pack32(low32(a) >> shift, high32(a) >> shift);
        }
        VX_INLINE static constexpr i64 bswap32(i64 a) noexcept {
            return pack32(bswap32_one(low32(a)), bswap32_one(high32(a)));
        }
        /// Low dword of `a`, high dword of `b`, in every lane.
        VX_INLINE static constexpr i64 blend_high32(i64 a, i64 b) noexcept { return pack32(low32(a), high32(b)); }

        template<Cmp C>
        VX_INLINE static constexpr mask cmp(f64 a, f64 b) noexcept {
            switch (C) {
            case Cmp::eq:
                return a == b;
            case Cmp::ne:
                return a != b;
            case Cmp::lt:
                return a < b;
            case Cmp::le:
                return a <= b;
            case Cmp::gt:
                return a > b;
            case Cmp::ge:
                return a >= b;
            }
            return false;
        }
        VX_INLINE static constexpr mask cmp_eq(i64 a, i64 b) noexcept { return a == b; }
        VX_INLINE static constexpr mask cmp_gt(i64 a, i64 b) noexcept { return a > b; }
        VX_INLINE static constexpr f64 blend(mask m, f64 if_true, f64 if_false) noexcept {
            return m ? if_true : if_false;
        }
        VX_INLINE static constexpr i64 blend(mask m, i64 if_true, i64 if_false) noexcept {
            return m ? if_true : if_false;
        }
        VX_INLINE static constexpr mask mask_none() noexcept { return false; }
        VX_INLINE static constexpr mask mask_first(std::size_t n) noexcept { return n != 0; }
        VX_INLINE static constexpr mask mask_and(mask a, mask b) noexcept { return a && b; }
        VX_INLINE static constexpr mask mask_or(mask a, mask b) noexcept { return a || b; }
        VX_INLINE static constexpr mask mask_xor(mask a, mask b) noexcept { return a != b; }
        VX_INLINE static constexpr mask mask_not(mask a) noexcept { return !a; }
        VX_INLINE static constexpr unsigned mask_bits(mask m) noexcept { return m ? 1u : 0u; }
        VX_INLINE static constexpr bool mask_all(mask m) noexcept { return m; }
        VX_INLINE static constexpr bool mask_any(mask m) noexcept { return m; }

        VX_INLINE static constexpr f64 bitcast_f64(i64 a) noexcept { return std::bit_cast<double>(a); }
        VX_INLINE static constexpr i64 bitcast_i64(f64 a) noexcept { return std::bit_cast<i64>(a); }
        VX_INLINE static constexpr f64 convert_f64(i64 a) noexcept { return static_cast<double>(a); }
        VX_INLINE static constexpr f64 convert_f64(idx a) noexcept { return static_cast<double>(a); }
        /// The x86 conversions, so that an out-of-range value gives INT32_MIN here as it does in a vector register.
        VX_INLINE static idx round_idx(f64 a) noexcept { return _mm_cvtsd_si32(_mm_set_sd(a)); }
        VX_INLINE static idx trunc_idx(f64 a) noexcept { return _mm_cvttsd_si32(_mm_set_sd(a)); }
        VX_INLINE static constexpr i64 widen_i64(idx a) noexcept { return a; }

        VX_INLINE static constexpr idx idx_splat(int v) noexcept { return v; }
        VX_INLINE static constexpr idx idx_add(idx a, idx b) noexcept {
            return static_cast<idx>(static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b));
        }
        VX_INLINE static idx idx_load(const std::int32_t* p) noexcept { return *p; }
        VX_INLINE static void idx_store(std::int32_t* out, idx v) noexcept { *out = v; }
        VX_INLINE static f64 gather(const double* base, idx i) noexcept { return base[i]; }
        VX_INLINE static f64 gather(const double* base, i64 i) noexcept { return base[i]; }
        /// `table[i & 7]` (eight doubles; only the low three bits of the index count, on every ABI).
        VX_INLINE static f64 lookup8(const double* table, i64 i) noexcept { return table[i & 7]; }
        VX_INLINE static void gather_adjacent(const double* base, idx k, f64& lo, f64& hi) noexcept {
            lo = base[k];
            hi = base[k + 1];
        }
        /// Writes the lanes selected by `m` to `out[0..n)` in lane order and returns `n`.
        VX_INLINE static unsigned compress_store(double* out, f64 v, mask m) noexcept {
            if (!m) {
                return 0u;
            }
            *out = v;
            return 1u;
        }
        VX_INLINE static unsigned compress_store(std::int64_t* out, i64 v, mask m) noexcept {
            if (!m) {
                return 0u;
            }
            *out = v;
            return 1u;
        }

      private:
        VX_INLINE static constexpr std::uint32_t low32(i64 a) noexcept {
            return static_cast<std::uint32_t>(static_cast<u64>(a));
        }
        VX_INLINE static constexpr std::uint32_t high32(i64 a) noexcept {
            return static_cast<std::uint32_t>(static_cast<u64>(a) >> 32);
        }
        VX_INLINE static constexpr i64 pack32(std::uint32_t lo, std::uint32_t hi) noexcept {
            return static_cast<i64>(static_cast<u64>(lo) | (static_cast<u64>(hi) << 32));
        }
        VX_INLINE static constexpr std::uint32_t bswap32_one(std::uint32_t x) noexcept {
            return ((x & 0xFFu) << 24) | ((x & 0xFF00u) << 8) | ((x >> 8) & 0xFF00u) | (x >> 24);
        }
    };

    static_assert(PrimsContract<Prims<abi::Scalar>>);

} // namespace detail
VX_TARGET_END
