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
///
/// The one operation that is NOT bit-identical across ABIs is `recip_estimate(a)`, an estimate of 1 / a: for a NaN a a
/// NaN, for a = +-0 +-inf, for a = +-inf +-0, and for 2^-1000 <= |a| <= 2^1000 a number with relative error at most
/// 2^-14 (the x86 `vrcp14pd`; the other ABIs give the correctly rounded quotient, which is within that). Elsewhere (a
/// subnormal, or a result that is not normal) it is unspecified, but a number or infinity or NaN, never a trap.
/// `fast_recip` says that it is cheaper than the division (a single instruction that does not occupy the divider), so
/// that a kernel may choose a refinement of it over `div`. simd_checks.cpp tests it against that bound.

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
        { P::fast_recip } -> std::convertible_to<bool>;

        // Construction and memory.
        { P::zero_f64() } -> std::same_as<typename P::f64>;
        { P::zero_i64() } -> std::same_as<typename P::i64>;
        { P::splat(d) } -> std::same_as<typename P::f64>;
        { P::splat(s) } -> std::same_as<typename P::i64>;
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
        { P::recip_estimate(f) } -> std::same_as<typename P::f64>;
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

        // 32-bit lanes of a 64-bit register: two independent dwords (low, high) per 64-bit lane.
        { P::add32(i, i) } -> std::same_as<typename P::i64>;
        { P::mullo32(i, i) } -> std::same_as<typename P::i64>;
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
    }) && (P::lanes != 4u || Transpose4Contract<P>);

} // namespace detail
VX_TARGET_END
