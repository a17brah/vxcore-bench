#pragma once

/// `Prims<abi::Pair<Half>>`: every primitive applied to both halves. The low half holds the lower lanes, and a
/// reduction folds the low half first, so `Pair<Avx2>` reduces exactly as `Avx512` does.

#include "vx/simd/prims_contract.hpp"
#include "vx/simd/prims_scalar.hpp"

VX_TARGET_BEGIN
namespace detail {

    template<class Half>
    struct Prims<abi::Pair<Half>> {
        using H = Prims<Half>;
        static constexpr std::size_t lanes = 2u * H::lanes;
        static constexpr std::size_t alignment = H::alignment;
        using f64 = PairReg<typename H::f64>;
        using i64 = PairReg<typename H::i64>;
        using mask = PairReg<typename H::mask>;
        using idx = PairReg<typename H::idx>;

      private:
        static constexpr std::size_t HL = H::lanes;
        VX_INLINE static constexpr std::size_t lo_n(std::size_t n) noexcept { return n < HL ? n : HL; }
        VX_INLINE static constexpr std::size_t hi_n(std::size_t n) noexcept { return n > HL ? n - HL : 0u; }

      public:
        VX_INLINE static f64 zero_f64() noexcept { return {H::zero_f64(), H::zero_f64()}; }
        VX_INLINE static i64 zero_i64() noexcept { return {H::zero_i64(), H::zero_i64()}; }
        VX_INLINE static f64 splat(double v) noexcept { return {H::splat(v), H::splat(v)}; }
        VX_INLINE static i64 splat(std::int64_t v) noexcept { return {H::splat(v), H::splat(v)}; }
        template<std::uint64_t C>
        VX_INLINE static i64 splat_const() noexcept {
            return {H::template splat_const<C>(), H::template splat_const<C>()};
        }
        VX_INLINE static i64 iota_i64() noexcept {
            return {H::iota_i64(), H::add(H::iota_i64(), H::splat(static_cast<std::int64_t>(HL)))};
        }

        VX_INLINE static f64 load(const double* p) noexcept { return {H::load(p), H::load(p + HL)}; }
        VX_INLINE static f64 loadu(const double* p) noexcept { return {H::loadu(p), H::loadu(p + HL)}; }
        VX_INLINE static i64 load(const std::int64_t* p) noexcept { return {H::load(p), H::load(p + HL)}; }
        VX_INLINE static i64 loadu(const std::int64_t* p) noexcept { return {H::loadu(p), H::loadu(p + HL)}; }
        VX_INLINE static f64 load_first(const double* p, std::size_t n) noexcept {
            return {H::load_first(p, lo_n(n)), H::load_first(p + HL, hi_n(n))};
        }
        VX_INLINE static i64 load_first(const std::int64_t* p, std::size_t n) noexcept {
            return {H::load_first(p, lo_n(n)), H::load_first(p + HL, hi_n(n))};
        }
        VX_INLINE static void store(double* p, const f64& v) noexcept {
            H::store(p, v.lo);
            H::store(p + HL, v.hi);
        }
        VX_INLINE static void storeu(double* p, const f64& v) noexcept {
            H::storeu(p, v.lo);
            H::storeu(p + HL, v.hi);
        }
        VX_INLINE static void store(std::int64_t* p, const i64& v) noexcept {
            H::store(p, v.lo);
            H::store(p + HL, v.hi);
        }
        VX_INLINE static void storeu(std::int64_t* p, const i64& v) noexcept {
            H::storeu(p, v.lo);
            H::storeu(p + HL, v.hi);
        }
        VX_INLINE static void store_first(double* p, std::size_t n, const f64& v) noexcept {
            H::store_first(p, lo_n(n), v.lo);
            H::store_first(p + HL, hi_n(n), v.hi);
        }
        VX_INLINE static void store_first(std::int64_t* p, std::size_t n, const i64& v) noexcept {
            H::store_first(p, lo_n(n), v.lo);
            H::store_first(p + HL, hi_n(n), v.hi);
        }

#define VX_PAIR_F1(name)                                                                                               \
    VX_INLINE static f64 name(const f64& a) noexcept { return {H::name(a.lo), H::name(a.hi)}; }
#define VX_PAIR_F2(name)                                                                                               \
    VX_INLINE static f64 name(const f64& a, const f64& b) noexcept {                                                   \
        return {H::name(a.lo, b.lo), H::name(a.hi, b.hi)};                                                             \
    }
#define VX_PAIR_F3(name)                                                                                               \
    VX_INLINE static f64 name(const f64& a, const f64& b, const f64& c) noexcept {                                     \
        return {H::name(a.lo, b.lo, c.lo), H::name(a.hi, b.hi, c.hi)};                                                 \
    }
#define VX_PAIR_I2(name)                                                                                               \
    VX_INLINE static i64 name(const i64& a, const i64& b) noexcept {                                                   \
        return {H::name(a.lo, b.lo), H::name(a.hi, b.hi)};                                                             \
    }
#define VX_PAIR_M2(name)                                                                                               \
    VX_INLINE static mask name(const mask& a, const mask& b) noexcept {                                                \
        return {H::name(a.lo, b.lo), H::name(a.hi, b.hi)};                                                             \
    }

        // clang-format off
        VX_PAIR_F2(add) VX_PAIR_F2(sub) VX_PAIR_F2(mul) VX_PAIR_F2(div) VX_PAIR_F2(min) VX_PAIR_F2(max)
        VX_PAIR_F1(neg) VX_PAIR_F1(abs) VX_PAIR_F1(sqrt) VX_PAIR_F1(floor) VX_PAIR_F1(ceil) VX_PAIR_F1(trunc)
        VX_PAIR_F1(round_even) VX_PAIR_F3(fma) VX_PAIR_F3(fnma)
            // clang-format on

            VX_INLINE static double reduce_add(const f64& a) noexcept {
            return H::reduce_add(a.lo) + H::reduce_add(a.hi);
        }
        VX_INLINE static double reduce_min(const f64& a) noexcept {
            const double lo = H::reduce_min(a.lo);
            const double hi = H::reduce_min(a.hi);
            return lo < hi ? lo : hi;
        }
        VX_INLINE static double reduce_max(const f64& a) noexcept {
            const double lo = H::reduce_max(a.lo);
            const double hi = H::reduce_max(a.hi);
            return lo > hi ? lo : hi;
        }

        // clang-format off
        VX_PAIR_I2(add) VX_PAIR_I2(sub) VX_PAIR_I2(mullo) VX_PAIR_I2(bit_and) VX_PAIR_I2(bit_or) VX_PAIR_I2(bit_xor)
        VX_PAIR_I2(bit_andnot)
            // clang-format on
            VX_INLINE static i64 sll(const i64& a, int shift) noexcept {
            return {H::sll(a.lo, shift), H::sll(a.hi, shift)};
        }
        VX_INLINE static i64 srl(const i64& a, int shift) noexcept {
            return {H::srl(a.lo, shift), H::srl(a.hi, shift)};
        }
        VX_PAIR_I2(add32)
        VX_PAIR_I2(mullo32)
        VX_PAIR_I2(mul_wide32) VX_PAIR_I2(blend_high32) VX_INLINE static i64 sll32(const i64& a, int shift) noexcept {
            return {H::sll32(a.lo, shift), H::sll32(a.hi, shift)};
        }
        VX_INLINE static i64 srl32(const i64& a, int shift) noexcept {
            return {H::srl32(a.lo, shift), H::srl32(a.hi, shift)};
        }
        VX_INLINE static i64 bswap32(const i64& a) noexcept { return {H::bswap32(a.lo), H::bswap32(a.hi)}; }

        template<Cmp C>
        VX_INLINE static mask cmp(const f64& a, const f64& b) noexcept {
            return {H::template cmp<C>(a.lo, b.lo), H::template cmp<C>(a.hi, b.hi)};
        }
        VX_INLINE static mask cmp_eq(const i64& a, const i64& b) noexcept {
            return {H::cmp_eq(a.lo, b.lo), H::cmp_eq(a.hi, b.hi)};
        }
        VX_INLINE static mask cmp_gt(const i64& a, const i64& b) noexcept {
            return {H::cmp_gt(a.lo, b.lo), H::cmp_gt(a.hi, b.hi)};
        }
        VX_INLINE static f64 blend(const mask& m, const f64& if_true, const f64& if_false) noexcept {
            return {H::blend(m.lo, if_true.lo, if_false.lo), H::blend(m.hi, if_true.hi, if_false.hi)};
        }
        VX_INLINE static i64 blend(const mask& m, const i64& if_true, const i64& if_false) noexcept {
            return {H::blend(m.lo, if_true.lo, if_false.lo), H::blend(m.hi, if_true.hi, if_false.hi)};
        }
        VX_INLINE static mask mask_none() noexcept { return {H::mask_none(), H::mask_none()}; }
        VX_INLINE static mask mask_first(std::size_t n) noexcept {
            return {H::mask_first(lo_n(n)), H::mask_first(hi_n(n))};
        }
        VX_PAIR_M2(mask_and)
        VX_PAIR_M2(mask_or) VX_PAIR_M2(mask_xor) VX_INLINE static mask mask_not(const mask& a) noexcept {
            return {H::mask_not(a.lo), H::mask_not(a.hi)};
        }
        VX_INLINE static unsigned mask_bits(const mask& m) noexcept {
            return H::mask_bits(m.lo) | (H::mask_bits(m.hi) << HL);
        }
        VX_INLINE static bool mask_all(const mask& m) noexcept { return H::mask_all(m.lo) && H::mask_all(m.hi); }
        VX_INLINE static bool mask_any(const mask& m) noexcept { return H::mask_any(m.lo) || H::mask_any(m.hi); }

        VX_INLINE static f64 bitcast_f64(const i64& a) noexcept { return {H::bitcast_f64(a.lo), H::bitcast_f64(a.hi)}; }
        VX_INLINE static i64 bitcast_i64(const f64& a) noexcept { return {H::bitcast_i64(a.lo), H::bitcast_i64(a.hi)}; }
        VX_INLINE static f64 convert_f64(const i64& a) noexcept { return {H::convert_f64(a.lo), H::convert_f64(a.hi)}; }
        VX_INLINE static f64 convert_f64(const idx& a) noexcept { return {H::convert_f64(a.lo), H::convert_f64(a.hi)}; }
        VX_INLINE static idx round_idx(const f64& a) noexcept { return {H::round_idx(a.lo), H::round_idx(a.hi)}; }
        VX_INLINE static idx trunc_idx(const f64& a) noexcept { return {H::trunc_idx(a.lo), H::trunc_idx(a.hi)}; }
        VX_INLINE static i64 widen_i64(const idx& a) noexcept { return {H::widen_i64(a.lo), H::widen_i64(a.hi)}; }

        VX_INLINE static idx idx_splat(int v) noexcept { return {H::idx_splat(v), H::idx_splat(v)}; }
        VX_INLINE static idx idx_add(const idx& a, const idx& b) noexcept {
            return {H::idx_add(a.lo, b.lo), H::idx_add(a.hi, b.hi)};
        }
        VX_INLINE static idx idx_load(const std::int32_t* p) noexcept { return {H::idx_load(p), H::idx_load(p + HL)}; }
        VX_INLINE static void idx_store(std::int32_t* out, const idx& v) noexcept {
            H::idx_store(out, v.lo);
            H::idx_store(out + HL, v.hi);
        }
        VX_INLINE static f64 gather(const double* base, const idx& i) noexcept {
            return {H::gather(base, i.lo), H::gather(base, i.hi)};
        }
        VX_INLINE static f64 gather(const double* base, const i64& i) noexcept {
            return {H::gather(base, i.lo), H::gather(base, i.hi)};
        }
        VX_INLINE static f64 lookup8(const double* table, const i64& i) noexcept {
            return {H::lookup8(table, i.lo), H::lookup8(table, i.hi)};
        }
        VX_INLINE static void gather_adjacent(const double* base, const idx& k, f64& lo, f64& hi) noexcept {
            H::gather_adjacent(base, k.lo, lo.lo, hi.lo);
            H::gather_adjacent(base, k.hi, lo.hi, hi.hi);
        }
        VX_INLINE static void gather_adjacent(const double* base, const i64& k, f64& lo, f64& hi) noexcept {
            H::gather_adjacent(base, k.lo, lo.lo, hi.lo);
            H::gather_adjacent(base, k.hi, lo.hi, hi.hi);
        }
        /// Lane `j` of output `i` is lane `i` of input `j`.
        VX_INLINE static void transpose4(f64& a, f64& b, f64& c, f64& d) noexcept {
            if constexpr (H::lanes == 4) {
                H::transpose4(a.lo, b.lo, c.lo, d.lo);
                H::transpose4(a.hi, b.hi, c.hi, d.hi);
            } else {
                static_assert(H::lanes == 2, "transpose4 needs four lanes");
                alignas(alignment) double rows[4][4], t[4][4];
                H::storeu(rows[0], a.lo);
                H::storeu(rows[0] + HL, a.hi);
                H::storeu(rows[1], b.lo);
                H::storeu(rows[1] + HL, b.hi);
                H::storeu(rows[2], c.lo);
                H::storeu(rows[2] + HL, c.hi);
                H::storeu(rows[3], d.lo);
                H::storeu(rows[3] + HL, d.hi);
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        t[i][j] = rows[j][i];
                    }
                }
                a.lo = H::loadu(t[0]);
                a.hi = H::loadu(t[0] + HL);
                b.lo = H::loadu(t[1]);
                b.hi = H::loadu(t[1] + HL);
                c.lo = H::loadu(t[2]);
                c.hi = H::loadu(t[2] + HL);
                d.lo = H::loadu(t[3]);
                d.hi = H::loadu(t[3] + HL);
            }
        }
        VX_INLINE static void transpose4(i64& a, i64& b, i64& c, i64& d) noexcept {
            if constexpr (H::lanes == 4) {
                H::transpose4(a.lo, b.lo, c.lo, d.lo);
                H::transpose4(a.hi, b.hi, c.hi, d.hi);
            } else {
                static_assert(H::lanes == 2, "transpose4 needs four lanes");
                alignas(alignment) std::int64_t rows[4][4], t[4][4];
                H::storeu(rows[0], a.lo);
                H::storeu(rows[0] + HL, a.hi);
                H::storeu(rows[1], b.lo);
                H::storeu(rows[1] + HL, b.hi);
                H::storeu(rows[2], c.lo);
                H::storeu(rows[2] + HL, c.hi);
                H::storeu(rows[3], d.lo);
                H::storeu(rows[3] + HL, d.hi);
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        t[i][j] = rows[j][i];
                    }
                }
                a.lo = H::loadu(t[0]);
                a.hi = H::loadu(t[0] + HL);
                b.lo = H::loadu(t[1]);
                b.hi = H::loadu(t[1] + HL);
                c.lo = H::loadu(t[2]);
                c.hi = H::loadu(t[2] + HL);
                d.lo = H::loadu(t[3]);
                d.hi = H::loadu(t[3] + HL);
            }
        }
        /// Writes the lanes selected by `m` to `out[0..n)` in lane order and returns `n`.
        VX_INLINE static unsigned compress_store(double* out, const f64& v, const mask& m) noexcept {
            const unsigned n = H::compress_store(out, v.lo, m.lo);
            return n + H::compress_store(out + n, v.hi, m.hi);
        }
        VX_INLINE static unsigned compress_store(std::int64_t* out, const i64& v, const mask& m) noexcept {
            const unsigned n = H::compress_store(out, v.lo, m.lo);
            return n + H::compress_store(out + n, v.hi, m.hi);
        }

#undef VX_PAIR_F1
#undef VX_PAIR_F2
#undef VX_PAIR_F3
#undef VX_PAIR_I2
#undef VX_PAIR_M2
    };

    static_assert(PrimsContract<Prims<abi::Pair<abi::Scalar>>>);

} // namespace detail
VX_TARGET_END
