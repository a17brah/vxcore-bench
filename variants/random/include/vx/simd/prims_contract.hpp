#pragma once

/// `detail::Prims<Abi>`: the instructions behind `Batch<T, Abi>`, one struct per ABI, and the only place an intrinsic
/// appears. `Batch` is written once over these names, so a new ABI is one struct that models `PrimsContract`.
///
/// Registers: `f64` (double lanes), `i64` (64-bit integer lanes), `mask` (one flag per 64-bit lane) and `idx` (one
/// int32 per lane, for table lookups). Functions overload on the register type.
///
/// Semantics every ABI implements, checked bitwise against `Prims<abi::Scalar>` (tests/vx/simd_checks.cpp):
///   - `min(a, b)` is `a < b ? a : b` and `max(a, b)` is `a > b ? a : b` (the x86 instruction; NaN and signed zero
///     follow from that definition).
///   - comparisons are IEEE: `ne` is true when either side is NaN, the five others are false.
///   - `reduce_add` is the pairwise tree of the lanes: adjacent lanes first, then adjacent pairs, so 8 lanes give
///     `((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))`. `reduce_min` and `reduce_max` use the same tree.
///   - `convert_f64(i64)` is exact rounding to nearest for every int64.
///   - `round_idx` and `trunc_idx` give INT32_MIN for a value outside int32 (the x86 conversion).
///   - `lookup8(table, i)` is `table[i & 7]` in every lane: eight doubles, from registers (no gather), only the low
///     three bits of an index count.
///   - `gather_adjacent(base, k, lo, hi)` is `lo = base[k]`, `hi = base[k + 1]` in every lane, for a table index `k`
///     of int32 (`idx`) or of int64 lanes, by loads of 16 bytes at scalar offsets: no gather instruction.
///   - `load_first(p, n)` reads `p[0..n)` and nothing else; `store_first(p, n, v)` writes `p[0..n)` and nothing else.
///   - `splat_const<C>()` is `splat(static_cast<std::int64_t>(C))` for a compile-time `C`: the same bits, built by the
///     cheapest instruction of the ABI (on AVX2 and AVX-512 a load of one 8-byte constant, see `ConstBits`).

#include "vx/base/config.hpp"
#include "vx/simd/abi.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>

VX_TARGET_BEGIN
namespace detail {

    /// Comparison predicates. All are quiet (no exception flag on a quiet NaN).
    enum class Cmp : int { eq, ne, lt, le, gt, ge };

    template<class Abi>
    struct Prims;

    /// The 8-byte object that `splat_const<C>` of the x86 ABIs broadcasts from memory: one load uop. `splat(C)` of the
    /// same integer is built in a general register (`movabs`, `vmovq`, `vpbroadcastq`: two uops on port 5, which the
    /// shuffles and much of a kernel's integer work use too), and the optimizer turns a `set1`, a cast of a broadcast
    /// double or a constant array back into that form; it leaves a broadcast alone that takes the address of an
    /// object. Hidden visibility keeps the access `rip`-relative in a shared library (`VxLocalize.cmake` makes the
    /// symbol private in the end anyway).
    template<std::uint64_t C>
    struct [[gnu::visibility("hidden")]] ConstBits {
        alignas(8) static constexpr std::uint64_t value = C;
    };

    /// A register pair: `lo` holds the lower lanes.
    template<class R>
    struct PairReg {
        R lo;
        R hi;
    };

    /// Four-lane ABIs also transpose a 4x4 block of 64-bit lanes in place.
    template<class P>
    concept Transpose4Contract = requires(typename P::f64 f, typename P::i64 i) {
        { P::transpose4(f, f, f, f) } -> std::same_as<void>;
        { P::transpose4(i, i, i, i) } -> std::same_as<void>;
    };

    template<class P>
    concept PrimsContract = (requires(typename P::f64 f, typename P::i64 i, typename P::mask m, typename P::idx x,
                                      double* pd, const double* cpd, std::int64_t* pi, const std::int64_t* cpi,
                                      std::int32_t* p32, double d, std::int64_t s, std::size_t n, int sh) {
                                { P::lanes } -> std::convertible_to<std::size_t>;
                                { P::alignment } -> std::convertible_to<std::size_t>;

                                // Construction and memory.
                                { P::zero_f64() } -> std::same_as<typename P::f64>;
                                { P::zero_i64() } -> std::same_as<typename P::i64>;
                                { P::splat(d) } -> std::same_as<typename P::f64>;
                                { P::splat(s) } -> std::same_as<typename P::i64>;
                                {
                                    P::template splat_const<std::uint64_t{0x3FF0000000000000}>()
                                } -> std::same_as<typename P::i64>;
                                { P::iota_i64() } -> std::same_as<typename P::i64>;
                                { P::load(cpd) } -> std::same_as<typename P::f64>;
                                { P::loadu(cpd) } -> std::same_as<typename P::f64>;
                                { P::load(cpi) } -> std::same_as<typename P::i64>;
                                { P::loadu(cpi) } -> std::same_as<typename P::i64>;
                                { P::load_first(cpd, n) } -> std::same_as<typename P::f64>;
                                { P::load_first(cpi, n) } -> std::same_as<typename P::i64>;
                                P::store(pd, f);
                                P::storeu(pd, f);
                                P::store(pi, i);
                                P::storeu(pi, i);
                                P::store_first(pd, n, f);
                                P::store_first(pi, n, i);

                                // double arithmetic.
                                { P::add(f, f) } -> std::same_as<typename P::f64>;
                                { P::sub(f, f) } -> std::same_as<typename P::f64>;
                                { P::mul(f, f) } -> std::same_as<typename P::f64>;
                                { P::div(f, f) } -> std::same_as<typename P::f64>;
                                { P::neg(f) } -> std::same_as<typename P::f64>;
                                { P::abs(f) } -> std::same_as<typename P::f64>;
                                { P::min(f, f) } -> std::same_as<typename P::f64>;
                                { P::max(f, f) } -> std::same_as<typename P::f64>;
                                { P::sqrt(f) } -> std::same_as<typename P::f64>;
                                { P::floor(f) } -> std::same_as<typename P::f64>;
                                { P::ceil(f) } -> std::same_as<typename P::f64>;
                                { P::trunc(f) } -> std::same_as<typename P::f64>;
                                { P::round_even(f) } -> std::same_as<typename P::f64>;
                                { P::fma(f, f, f) } -> std::same_as<typename P::f64>;
                                { P::fnma(f, f, f) } -> std::same_as<typename P::f64>;
                                { P::reduce_add(f) } -> std::same_as<double>;
                                { P::reduce_min(f) } -> std::same_as<double>;
                                { P::reduce_max(f) } -> std::same_as<double>;

                                // 64-bit integer arithmetic (wrapping) and bits.
                                { P::add(i, i) } -> std::same_as<typename P::i64>;
                                { P::sub(i, i) } -> std::same_as<typename P::i64>;
                                { P::mullo(i, i) } -> std::same_as<typename P::i64>;
                                { P::bit_and(i, i) } -> std::same_as<typename P::i64>;
                                { P::bit_or(i, i) } -> std::same_as<typename P::i64>;
                                { P::bit_xor(i, i) } -> std::same_as<typename P::i64>;
                                { P::bit_andnot(i, i) } -> std::same_as<typename P::i64>;
                                { P::sll(i, sh) } -> std::same_as<typename P::i64>;
                                { P::srl(i, sh) } -> std::same_as<typename P::i64>;

                                // 32-bit lanes of a 64-bit register: two independent dwords (low, high) per 64-bit
                                // lane.
                                { P::add32(i, i) } -> std::same_as<typename P::i64>;
                                { P::mullo32(i, i) } -> std::same_as<typename P::i64>;
                                { P::mul_wide32(i, i) } -> std::same_as<typename P::i64>;
                                { P::sll32(i, sh) } -> std::same_as<typename P::i64>;
                                { P::srl32(i, sh) } -> std::same_as<typename P::i64>;
                                { P::bswap32(i) } -> std::same_as<typename P::i64>;
                                { P::blend_high32(i, i) } -> std::same_as<typename P::i64>;

                                // Comparison, masks, selection.
                                { P::template cmp<Cmp::lt>(f, f) } -> std::same_as<typename P::mask>;
                                { P::cmp_eq(i, i) } -> std::same_as<typename P::mask>;
                                { P::cmp_gt(i, i) } -> std::same_as<typename P::mask>;
                                { P::blend(m, f, f) } -> std::same_as<typename P::f64>;
                                { P::blend(m, i, i) } -> std::same_as<typename P::i64>;
                                { P::mask_none() } -> std::same_as<typename P::mask>;
                                { P::mask_first(n) } -> std::same_as<typename P::mask>;
                                { P::mask_and(m, m) } -> std::same_as<typename P::mask>;
                                { P::mask_or(m, m) } -> std::same_as<typename P::mask>;
                                { P::mask_xor(m, m) } -> std::same_as<typename P::mask>;
                                { P::mask_not(m) } -> std::same_as<typename P::mask>;
                                { P::mask_bits(m) } -> std::same_as<unsigned>;
                                { P::mask_all(m) } -> std::same_as<bool>;
                                { P::mask_any(m) } -> std::same_as<bool>;

                                // Conversions.
                                { P::bitcast_f64(i) } -> std::same_as<typename P::f64>;
                                { P::bitcast_i64(f) } -> std::same_as<typename P::i64>;
                                { P::convert_f64(i) } -> std::same_as<typename P::f64>;
                                { P::convert_f64(x) } -> std::same_as<typename P::f64>;
                                { P::round_idx(f) } -> std::same_as<typename P::idx>;
                                { P::trunc_idx(f) } -> std::same_as<typename P::idx>;
                                { P::widen_i64(x) } -> std::same_as<typename P::i64>;

                                // Indices and table lookups.
                                { P::idx_splat(sh) } -> std::same_as<typename P::idx>;
                                { P::idx_load(static_cast<const std::int32_t*>(p32)) } -> std::same_as<typename P::idx>;
                                { P::idx_add(x, x) } -> std::same_as<typename P::idx>;
                                P::idx_store(p32, x);
                                { P::gather(cpd, x) } -> std::same_as<typename P::f64>;
                                { P::gather(cpd, i) } -> std::same_as<typename P::f64>;
                                { P::lookup8(cpd, i) } -> std::same_as<typename P::f64>;
                                P::gather_adjacent(cpd, x, f, f);
                                P::gather_adjacent(cpd, i, f, f);
                                { P::compress_store(pd, f, m) } -> std::same_as<unsigned>;
                                { P::compress_store(pi, i, m) } -> std::same_as<unsigned>;
                            }) &&
                            (P::lanes != 4u || Transpose4Contract<P>);

} // namespace detail
VX_TARGET_END
