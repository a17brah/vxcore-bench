#pragma once

/// `BatchOps<Abi>`: the backend that runs the kernels of `cores.hpp` on `Batch<double, Abi>`. There is one backend
/// for every width: `BatchOps<abi::Scalar>` is what a plain `double` goes through, so no second implementation
/// exists that could disagree with the vector one.
///
/// Semantics taken from Vector's `BatchOps` (the backend its 4-lane production path runs), so that the port moves no
/// number: `neg(a)` is `0 - a`, `round_nearest` is the add-and-subtract of 2^52 + 2^51 (exact for |a| < 2^51), and
/// `pow2(n)` builds the exponent field directly (see `ldexp_fast`).

#include "vx/math/kernels/cores.hpp"
#include "vx/simd/batch.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

VX_TARGET_BEGIN
namespace math::kernels {

    /// `mantissa * 2^n` for an integer-valued `n`, by writing the biased exponent. `n` is clamped to +-2098 before
    /// the conversion to an integer; `n > 1024` gives infinity and `n < -1022` gives zero (no subnormal scale), so a
    /// kernel that needs a subnormal result applies its power of two in two halves.
    template<class Abi>
    [[nodiscard]] VX_INLINE Batch<double, Abi> ldexp_fast(const Batch<double, Abi>& mantissa,
                                                          const Batch<double, Abi>& n) noexcept {
        using V = Batch<double, Abi>;
        using U = Batch<std::uint64_t, Abi>;
        const V clamped = min(max(n, V(-2098.0)), V(2098.0));
        const U exponent = bit_cast<std::uint64_t>(convert<std::int64_t>(round_to_index(clamped)));
        V scale = bit_cast<double>((exponent + U::template splat_const<1023u>()) << 52);
        scale = select(n > V(1024.0), V(std::numeric_limits<double>::infinity()), scale);
        scale = select(n < V(-1022.0), V(0.0), scale);
        return mantissa * scale;
    }

    namespace fwd {
        // `BatchOps` has members named `abs`, `sqrt`, ...; inside it those names hide the batch functions, which are
        // found only through their arguments. These forward to them from outside the class.
        template<class V>
        [[nodiscard]] VX_INLINE V abs_of(const V& a) noexcept {
            return abs(a);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V sqrt_of(const V& a) noexcept {
            return sqrt(a);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V floor_of(const V& a) noexcept {
            return floor(a);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V copysign_of(const V& m, const V& s) noexcept {
            return copysign(m, s);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V fma_of(const V& a, const V& b, const V& c) noexcept {
            return fma(a, b, c);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V fnma_of(const V& a, const V& b, const V& c) noexcept {
            return fnma(a, b, c);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V min_of(const V& a, const V& b) noexcept {
            return min(a, b);
        }
        template<class V>
        [[nodiscard]] VX_INLINE V max_of(const V& a, const V& b) noexcept {
            return max(a, b);
        }
    } // namespace fwd

    /// `abi::Avx512` and the `Pair`s of it, in a file compiled for AVX-512: the ABIs that have the 512-bit operations
    /// of `BatchOps` (`reduce16`, `lookup16`, `nabs`, `fma_rz`, `scale_floor`, and `getmant75`, `getexp`,
    /// `lookup16_bits` of the logarithm, and the register rows of `lookup_rows`). A `Pair` runs each half through them,
    /// so that it gives the bits of its half.
    template<class Abi>
    inline constexpr bool zmm_abi_v = false;
#if VX_HAS_AVX512
    template<>
    inline constexpr bool zmm_abi_v<abi::Avx512> = true;
#endif
    template<class Half>
    inline constexpr bool zmm_abi_v<abi::Pair<Half>> = zmm_abi_v<Half>;

    /// The coefficient rows of `Tab` (`Rows` rows of 2^Stride doubles) as columns of 32: `t[j * 32 + r]` is
    /// `Tab[min(r, Rows - 1) * 2^Stride + j]`, the form a register table (two `vpermt2pd` and a blend) reads.
    template<const double* Tab, unsigned Rows, int Stride, int N>
    struct RowColumns {
        static constexpr std::array<double, 32 * N> make() {
            std::array<double, 32 * N> a{};
            for (int j = 0; j < N; ++j) {
                for (unsigned r = 0; r < 32; ++r) {
                    a[static_cast<std::size_t>(j) * 32 + r] = Tab[(r < Rows ? r : Rows - 1) * (1u << Stride) + j];
                }
            }
            return a;
        }
        alignas(64) static constexpr std::array<double, 32 * N> t = make();
    };

    template<class Abi>
    struct BatchOps {
        using V = Batch<double, Abi>;
        using U = Batch<std::uint64_t, Abi>;
        using val = V;

        VX_INLINE static V k(double c) noexcept { return V(c); }

        /// Whether `pool` reads rows from memory: on `abi::Avx2` only (a row has four copies; a `Pair` of it takes the
        /// scalars).
        static constexpr bool pooled = std::is_same_v<Abi, abi::Avx2>;
        template<std::size_t N>
        struct PoolView {
            const ConstPool<N>* p;
            VX_INLINE V operator()(std::size_t i) const noexcept {
                if constexpr (pooled) {
                    return V::load(p->w[i]);
                } else {
                    return V(p->s[i]);
                }
            }
        };
        /// The constants of `c`, see `ConstPool`. Called once per kernel: the pointer is hidden from the compiler here,
        /// and every constant afterwards is `[pointer + 32 i]`.
        template<std::size_t N>
        VX_INLINE static PoolView<N> pool(const ConstPool<N>& c) noexcept {
            const ConstPool<N>* p = &c;
            if constexpr (pooled) {
                asm("" : "+r"(p));
            }
            return PoolView<N>{p};
        }
        VX_INLINE static V mul(const V& a, const V& b) noexcept { return a * b; }
        VX_INLINE static V add(const V& a, const V& b) noexcept { return a + b; }
        VX_INLINE static V sub(const V& a, const V& b) noexcept { return a - b; }
        VX_INLINE static V div(const V& a, const V& b) noexcept { return a / b; }
        /// `0 - a`: the negation of +0 is +0 here, not -0.
        VX_INLINE static V neg(const V& a) noexcept { return V(0.0) - a; }
        VX_INLINE static V abs(const V& a) noexcept { return fwd::abs_of(a); }
        VX_INLINE static V sqrt(const V& a) noexcept { return fwd::sqrt_of(a); }
        VX_INLINE static V floor(const V& a) noexcept { return fwd::floor_of(a); }
        VX_INLINE static V copysign(const V& m, const V& s) noexcept {
#if VX_HAS_AVX512
            if constexpr (zmm) {
                return copysign_zmm(m, s);
            } else
#endif
                return fwd::copysign_of(m, s);
        }
        VX_INLINE static V fma(const V& a, const V& b, const V& c) noexcept { return fwd::fma_of(a, b, c); }
        /// `c - a b` with one rounding (`vfnmadd`): the product is negated exactly.
        VX_INLINE static V fnma(const V& a, const V& b, const V& c) noexcept { return fwd::fnma_of(a, b, c); }
        /// The x86 `vminpd` / `vmaxpd`: `a < b ? a : b` and `a > b ? a : b`, so a NaN in either operand gives `b`.
        VX_INLINE static V min(const V& a, const V& b) noexcept { return fwd::min_of(a, b); }
        VX_INLINE static V max(const V& a, const V& b) noexcept { return fwd::max_of(a, b); }

        /// Nearest integer, ties to even, for |a| < 2^51.
        VX_INLINE static V round_nearest(const V& a) noexcept {
            const V shift(6755399441055744.0); // 2^52 + 2^51
            return (a + shift) - shift;
        }

        /// `2^n` for an integer-valued `n`: the biased exponent n + 1023 written into the exponent field, `n` clamped
        /// to [-1023, 1024] first, so that 1024 and above give +inf and -1023 and below give +0 (no subnormal powers
        /// of two, like `ldexp_fast`). Adding 2^52 + 1023 puts n + 1023 in the low bits of the sum, and the shift by
        /// 52 drops the rest: four operations, none of the integer conversion and the two selects of `ldexp_fast`
        /// (a NaN `n` gives +0 here, where `ldexp_fast` gave an arbitrary number).
        VX_INLINE static V pow2(const V& n) noexcept {
            const V c = min(max(n, V(-1023.0)), V(1024.0));
            return bit_cast<double>(bit_cast<std::uint64_t>(c + V(4503599627370496.0 + 1023.0)) << 52);
        }

        /// `v * 2^n` for an integer-valued `n`. On AVX-512 one `vscalefpd`, which rounds the one product like the
        /// multiplication by the exact power of two and gives the same result wherever `pow2(n)` is exact: for `n` in
        /// [-1022, 1023] (every use in the kernels: `scale_pow2` splits an exponent of [-2044, 2046] in two halves).
        /// Outside it `v * pow2(n)` is `v` times 0 or infinity (NaN for a zero `v`), which `vscalefpd` is not.
        VX_INLINE static V scale2(const V& v, const V& n) noexcept {
#if VX_HAS_AVX512
            if constexpr (std::is_same_v<Abi, abi::Avx512>) {
                return V::from_register(_mm512_scalef_pd(v.data, n.data));
            } else
#endif
                return v * pow2(n);
        }

        /// Whether the 512-bit operations below exist: `Abi` is `abi::Avx512`, or a `Pair` of it (each half goes
        /// through the operation, so a `Pair` gives the bits of `Avx512`), and the file is compiled for v4. A core that
        /// has a shorter form on AVX-512 tests this in an `if constexpr`; everything it computes there stays inside the
        /// accuracy of the function (not the bits of the other widths), see `exp2_zmm` and `cos_fast`.
        static constexpr bool zmm = zmm_abi_v<Abi>;

#if VX_HAS_AVX512
        /// `x - round(16 x) / 16` (ties to even), in [-1/32, 1/32], exact: `vreducepd` at four fraction bits. +-inf
        /// gives 0 (so that `exp2_zmm` is 2^k for it), NaN gives NaN, and a tiny `x` of either sign gives `x`.
        VX_INLINE static V reduce16(const V& x) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::reduce16(low_half(x)), H::reduce16(high_half(x)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(_mm512_reduce_pd(x.data, 0x40));
            }
        }
        /// `table[i & 15]` for a table of sixteen doubles, read from two registers (`vpermi2pd`, which looks at the low
        /// four bits of every index); an exact selection.
        VX_INLINE static V lookup16(const double* table, const U& i) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::lookup16(table, low_half(i)), H::lookup16(table, high_half(i)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(
                    _mm512_permutex2var_pd(_mm512_loadu_pd(table), i.data, _mm512_loadu_pd(table + 8)));
            }
        }
        /// `lookup16` of a table of bits.
        VX_INLINE static U lookup16_bits(const std::uint64_t* table, const U& i) noexcept {
            return bit_cast<std::uint64_t>(lookup16(reinterpret_cast<const double*>(table), i));
        }
        /// The mantissa of x scaled into [0.75, 1.5) by `vgetmantpd`: NaN for a negative x (-inf too) and for a NaN,
        /// +-1 for +-0 (the sign kept), 1 for +inf, a subnormal x normalised first.
        VX_INLINE static V getmant75(const V& x) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::getmant75(low_half(x)), H::getmant75(high_half(x)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(_mm512_getmant_pd(x.data, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_nan));
            }
        }
        /// floor(log2 |x|) as a double by `vgetexppd`: -inf for +-0, +inf for +-inf, NaN for a NaN, a subnormal x
        /// normalised first.
        VX_INLINE static V getexp(const V& x) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::getexp(low_half(x)), H::getexp(high_half(x)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(_mm512_getexp_pd(x.data));
            }
        }
        /// `copysign` in one `vpternlogq` (the generic form takes an `and` besides: GCC does not merge the three
        /// operations).
        VX_INLINE static V copysign_zmm(const V& m, const V& s) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::copysign_zmm(low_half(m), low_half(s)), H::copysign_zmm(high_half(m), high_half(s)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                const __m512i sign = _mm512_castpd_si512(_mm512_set1_pd(-0.0));
                return V::from_register(_mm512_castsi512_pd(_mm512_ternarylogic_epi64(
                    sign, _mm512_castpd_si512(s.data), _mm512_castpd_si512(m.data), 0xCA))); // sign ? s : m
            }
        }
        /// `1 / sqrt(x)` to 14 bits (`vrsqrt14pd`, relative error below 2^-14): +inf for +0, NaN for a negative x (and
        /// for NaN), +0 for +inf. The start of the Goldschmidt steps of `neg2_sqrt` (cores.hpp), for the loops where
        /// the zmm square root (18 cycles of the divider on Granite Rapids, against 2 for this) is the bottleneck.
        /// Intel and AMD return different 14-bit values: a caller may rely on the bound of the error only.
        VX_INLINE static V rsqrt14(const V& x) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::rsqrt14(low_half(x)), H::rsqrt14(high_half(x)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(_mm512_rsqrt14_pd(x.data));
            }
        }
        /// `-|x|`: the sign bit set, one `vpor`; NaN stays NaN.
        VX_INLINE static V nabs(const V& x) noexcept {
            static_assert(zmm);
            return bit_cast<double>(bit_cast<std::uint64_t>(x) | kbits<0x8000000000000000ULL>());
        }
        /// `a b + c` with its one rounding toward zero (`vfmadd {rz-sae}`). With a positive sum in [2^52, 2^53) (an
        /// ulp of 1) it is the floor of the sum: the integer part of `a b` plus the integer in `c`.
        VX_INLINE static V fma_rz(const V& a, const V& b, const V& c) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::fma_rz(low_half(a), low_half(b), low_half(c)),
                            H::fma_rz(high_half(a), high_half(b), high_half(c)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(
                    _mm512_fmadd_round_pd(a.data, b.data, c.data, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
            }
        }
        /// `v * 2^floor(x)` in one `vscalefpd`, rounded once: overflow gives +inf and underflow rounds gradually to 0
        /// (the result is correct whatever `x` is: +inf gives +inf, -inf gives 0, NaN gives NaN, a NaN `v` gives NaN).
        VX_INLINE static V scale_floor(const V& v, const V& x) noexcept {
            if constexpr (abi::is_pair_v<Abi>) {
                using H = BatchOps<typename Abi::half>;
                return join(H::scale_floor(low_half(v), low_half(x)), H::scale_floor(high_half(v), high_half(x)));
            } else {
                static_assert(std::is_same_v<Abi, abi::Avx512>);
                return V::from_register(_mm512_scalef_pd(v.data, x.data));
            }
        }
#endif

        /// `bits` has its sign bit set ? t : f. The sign bit as the selector saves the compare and the conversion of
        /// a flag to 0.0 or 2.0 where a kernel already holds the bits (the parity of an integer in the low bit,
        /// shifted to bit 63).
        VX_INLINE static V select_sign(const U& bits, const V& t, const V& f) noexcept {
            return select(bit_cast<std::int64_t>(bits) < Batch<std::int64_t, Abi>(0), t, f);
        }

        /// `first = select_sign(odd, b, a)` and `second = select_sign(odd, a, b)`: the two operands swapped in the
        /// lanes where the sign bit of `odd` is set. On `Avx2` this is an xor, an and under the mask and two xors, four
        /// simple operations, where two `vblendvpd` are three micro-operations each on Golden Cove (tan: 3 to 4 percent
        /// faster there, neutral on Zen 4 and 5). Elsewhere a blend is one operation (a mask register on AVX-512), so
        /// the two selects stay.
        VX_INLINE static void swap_sign(const U& odd, const V& a, const V& b, V& first, V& second) noexcept {
            if constexpr (!std::is_same_v<Abi, abi::Avx2>) {
                first = select_sign(odd, b, a);
                second = select_sign(odd, a, b);
            } else {
                const U m =
                    select(bit_cast<std::int64_t>(odd) < Batch<std::int64_t, Abi>(0), kbits<~0ULL>(), kbits<0>());
                const U ua = bit_cast<std::uint64_t>(a), ub = bit_cast<std::uint64_t>(b);
                const U t = (ua ^ ub) & m;
                first = bit_cast<double>(ua ^ t);
                second = bit_cast<double>(ub ^ t);
            }
        }

        /// `x = m * 2^e` with `m` in [0.5, 1), for a positive normal `x`.
        VX_INLINE static void frexp_parts(const V& x, V& m, V& e) noexcept {
            const U bits = bit_cast<std::uint64_t>(x);
            m = bit_cast<double>((bits & kbits<0x000FFFFFFFFFFFFFULL>()) | kbits<0x3FE0000000000000ULL>());
            const U biased = (bits >> 52) & kbits<0x7FFULL>();
            // A small integer to double through the 2^52 offset, then the bias.
            e = bit_cast<double>(biased | kbits<0x4330000000000000ULL>()) - V(4503599627370496.0 + 1022.0);
        }

        /// `a < b ? t : f`.
        VX_INLINE static V select_lt(const V& a, const V& b, const V& t, const V& f) noexcept {
            return select(a < b, t, f);
        }

        /// `table[i]` in every lane, for an integer-valued `i` in [0, size of the table): a plain load of one double
        /// (the conversion of such an `i` to an index is exact), so every ABI gives the same bits. An `i` outside the
        /// table reads outside it: the caller keeps every lane in range, also the lanes whose result it discards.
        VX_INLINE static V lookup(const double* table, const V& i) noexcept { return gather(table, round_to_index(i)); }

        /// `lo = table[2 i]` and `hi = table[2 i + 1]` in every lane, for an integer-valued `i` with both entries
        /// inside the table: one 16-byte load per lane at a scalar offset (`gather_adjacent`), no gather instruction,
        /// which is several times slower than the loads on the CPUs that mitigate Gather Data Sampling and on AMD Zen.
        /// Plain loads of doubles, so every ABI gives the same bits. A NaN or an `i` outside the table reads outside
        /// it: the caller keeps every lane in range, also the lanes whose result it discards.
        VX_INLINE static void lookup_pair(const double* table, const V& i, V& lo, V& hi) noexcept {
            auto k = round_to_index(i);
            k = k + k;
            // Through memory: the optimizer would turn the store and scalar reloads of `gather_adjacent` into
            // vpextrd, which costs two uops each on the ports of the fma; loads of the stored indices cost none.
            std::int32_t slot[decltype(k)::lanes];
            k.store(slot);
            __asm__ volatile("" : "+m"(slot));
            const auto r = gather_adjacent(table, decltype(k)::load(slot));
            lo = r.lo;
            hi = r.hi;
        }

        /// The registers `raw[0..N)` as batches.
        template<int N, int... J>
        VX_INLINE static std::array<V, N> rows_wrap(typename V::register_type (&raw)[N],
                                                    std::integer_sequence<int, J...>) noexcept {
            return std::array<V, N>{V::from_register(raw[J])...};
        }

        /// One coefficient pair of `lookup_rows` per instantiation (recursion, not a loop or a lambda, which the
        /// optimizer leaves as a call or a loop): `out[J]` and `out[J + 1]` from the 16-byte rows at `off[l] + J`.
        template<int J, int N>
        VX_INLINE static void rows_pairs(const double* table, const std::size_t (&off)[V::lanes],
                                         typename V::register_type (&out)[N]) noexcept {
            if constexpr (J < N) {
#if VX_HAS_AVX512
                if constexpr (std::is_same_v<Abi, abi::Avx512>) {
                    const __m256d a0 = _mm256_loadu2_m128d(table + off[2] + J, table + off[0] + J);
                    const __m256d a1 = _mm256_loadu2_m128d(table + off[6] + J, table + off[4] + J);
                    const __m256d b0 = _mm256_loadu2_m128d(table + off[3] + J, table + off[1] + J);
                    const __m256d b1 = _mm256_loadu2_m128d(table + off[7] + J, table + off[5] + J);
                    const __m512d r0246 = _mm512_insertf64x4(_mm512_castpd256_pd512(a0), a1, 1);
                    const __m512d r1357 = _mm512_insertf64x4(_mm512_castpd256_pd512(b0), b1, 1);
                    out[J] = _mm512_unpacklo_pd(r0246, r1357);
                    out[J + 1] = _mm512_unpackhi_pd(r0246, r1357);
                } else
#endif
#if VX_HAS_AVX2
                    if constexpr (std::is_same_v<Abi, abi::Avx2>) {
                    const __m256d r02 = _mm256_loadu2_m128d(table + off[2] + J, table + off[0] + J);
                    const __m256d r13 = _mm256_loadu2_m128d(table + off[3] + J, table + off[1] + J);
                    out[J] = _mm256_unpacklo_pd(r02, r13);
                    out[J + 1] = _mm256_unpackhi_pd(r02, r13);
                } else
#endif
                {
                    static_cast<void>(table);
                    static_cast<void>(off);
                    static_cast<void>(out);
                }
                rows_pairs<J + 2, N>(table, off, out);
            }
        }

        /// One coefficient of `lookup_rows` from registers (AVX-512): the column `J` of the 32 rows of `Tab` is four
        /// registers of 8; two `vpermt2pd` read the rows 0 to 15 and 16 to 31 (the index is `ri` & 15, `vpermt2pd`
        /// reads four bits) and a blend by bit 4 of the row takes the one that holds it.
#if VX_HAS_AVX512
        template<int J, int N, const double* Tab, unsigned Rows, int Stride>
        VX_INLINE static void rows_regs(__m512i ri, __mmask8 hi, typename V::register_type (&out)[N]) noexcept {
            if constexpr (J < N) {
                if constexpr (std::is_same_v<Abi, abi::Avx512>) {
                    const double* c = RowColumns<Tab, Rows, Stride, N>::t.data() + J * 32;
                    const __m512d a = _mm512_permutex2var_pd(_mm512_load_pd(c), ri, _mm512_load_pd(c + 8));
                    const __m512d b = _mm512_permutex2var_pd(_mm512_load_pd(c + 16), ri, _mm512_load_pd(c + 24));
                    out[J] = _mm512_mask_blend_pd(hi, a, b);
                }
                rows_regs<J + 1, N, Tab, Rows, Stride>(ri, hi, out);
            }
        }
#endif

        /// The coefficient rows of a piecewise polynomial: element `j` of the result, in lane `l`, is
        /// `table[r * 2^StrideLog2 + j]` for `j < N` (N even), where `r` is the row number in the low 32 bits of lane
        /// `l` of `row`, taken as an unsigned integer and limited to `Rows - 1`: a row number below the table (a
        /// wrapped negative one) or beyond it is the last row, so that every lane, also one whose result the caller
        /// discards, reads inside the table. One 16-byte load per lane and coefficient pair, no gather instruction; the
        /// loads are plain loads of doubles, so every ABI gives the same bits.
        ///
        /// With `InRegs` and `Tab` given (the same table, as a template argument; at most 32 rows) AVX-512 reads the
        /// rows from registers instead (`InRegs` says so rather than `Tab != nullptr`, which the sanitizers'
        /// -fno-delete-null-pointer-checks keeps from being a constant expression): a column of the table is 32
        /// doubles in four registers, so a coefficient is two `vpermt2pd` and a blend (3 uops on the ports of the fma,
        /// and 58 vector instructions for a polynomial of degree 11 over 32 rows where the 16-byte loads and shuffles
        /// took 80). No memory access depends on the row, so the stores, the reloads and the shuffles of the loads are
        /// gone, and the same values are read: the bits are those of the loads.
        ///
        /// On AVX2 and AVX-512 the limit and the shift are applied to all the dwords of a register (on AVX2 the odd
        /// dwords are the high halves of the lanes and ignored; on AVX-512 `vpermd` first packs the low dwords of the
        /// eight lanes into one half), which is stored and read back as scalars: through memory, because the optimizer
        /// would otherwise take the offsets out with `vmovd` and `vpextrd`, two uops each on the ports of the fma. On
        /// Cascade Lake that was measured equal to extracting them (the benchmark's per-call stack protector and frame
        /// are the only difference), and the memory form costs the fma ports nothing.
        template<int N, unsigned Rows, int StrideLog2, const double* Tab = nullptr, bool InRegs = false>
        VX_INLINE static std::array<V, N> lookup_rows(const double* table, const U& row) noexcept {
            static_assert(N > 0 && N % 2 == 0 && N <= (1 << StrideLog2));
#if VX_HAS_AVX512
            if constexpr (std::is_same_v<Abi, abi::Avx512> && InRegs) {
                static_assert(Rows <= 32);
                const __m512i ri = _mm512_min_epu64(row.data, kbits<Rows - 1>().data);
                const __mmask8 hi = _mm512_test_epi64_mask(ri, kbits<16>().data);
                typename V::register_type raw[N];
                rows_regs<0, N, Tab, Rows, StrideLog2>(ri, hi, raw);
                return rows_wrap<N>(raw, std::make_integer_sequence<int, N>{});
            } else if constexpr (std::is_same_v<Abi, abi::Avx512>) {
                const __m256i lo = _mm512_castsi512_si256(_mm512_permutexvar_epi32(
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0), row.data));
                const __m256i r =
                    _mm256_slli_epi32(_mm256_min_epu32(lo, _mm256_set1_epi32(static_cast<int>(Rows - 1))), StrideLog2);
                alignas(32) std::int32_t kk[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(kk), r);
                __asm__ volatile("" : "+m"(kk)); // the offsets are reloaded from memory, not extracted (vpextrd)
                const std::size_t off[8] = {static_cast<std::uint32_t>(kk[0]), static_cast<std::uint32_t>(kk[1]),
                                            static_cast<std::uint32_t>(kk[2]), static_cast<std::uint32_t>(kk[3]),
                                            static_cast<std::uint32_t>(kk[4]), static_cast<std::uint32_t>(kk[5]),
                                            static_cast<std::uint32_t>(kk[6]), static_cast<std::uint32_t>(kk[7])};
                typename V::register_type raw[N];
                rows_pairs<0, N>(table, off, raw);
                return rows_wrap<N>(raw, std::make_integer_sequence<int, N>{});
            } else
#endif
#if VX_HAS_AVX2
                if constexpr (std::is_same_v<Abi, abi::Avx2>) {
                const __m256i r = _mm256_slli_epi32(
                    _mm256_min_epu32(row.data, _mm256_set1_epi32(static_cast<int>(Rows - 1))), StrideLog2);
                alignas(32) std::int32_t kk[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(kk), r);
                __asm__ volatile("" : "+m"(kk));
                const std::size_t off[4] = {static_cast<std::uint32_t>(kk[0]), static_cast<std::uint32_t>(kk[2]),
                                            static_cast<std::uint32_t>(kk[4]), static_cast<std::uint32_t>(kk[6])};
                typename V::register_type raw[N];
                rows_pairs<0, N>(table, off, raw);
                return rows_wrap<N>(raw, std::make_integer_sequence<int, N>{});
            } else
#endif
            {
                std::array<V, N> out;
                alignas(64) std::uint64_t rb[V::lanes];
                row.store(rb);
                alignas(64) double tmp[N][V::lanes];
                for (std::size_t l = 0; l < V::lanes; ++l) {
                    unsigned r = static_cast<unsigned>(rb[l]);
                    if (r > Rows - 1) {
                        r = Rows - 1;
                    }
                    const double* src = table + (static_cast<std::size_t>(r) << StrideLog2);
                    for (int j = 0; j < N; ++j) {
                        tmp[j][l] = src[j];
                    }
                }
                for (int j = 0; j < N; ++j) {
                    out[j] = V::load(tmp[j]);
                }
                return out;
            }
        }

        /// Whether some lane has `a < b`. Only for skipping work whose result every lane would discard: a core's
        /// results never depend on it (a backend that cannot tell, a tracer for instance, may return true).
        VX_INLINE static bool any_lt(const V& a, const V& b) noexcept { return any_of(a < b); }

        // The bits of a double as an unsigned 64-bit integer, for table-driven kernels. Integer arithmetic wraps
        // modulo 2^64; shifts are logical.
        using bits = U;
        /// The integer `C` in every lane, for a compile-time `C`: a load from memory on AVX2 and AVX-512, where `U(C)`
        /// builds it in a general register (see `detail::ConstBits`). Written `kbits<C>(b)` in a kernel.
        template<std::uint64_t C>
        VX_INLINE static U kbits() noexcept {
            return U::template splat_const<C>();
        }
        VX_INLINE static U to_bits(const V& a) noexcept { return bit_cast<std::uint64_t>(a); }
        VX_INLINE static V from_bits(const U& a) noexcept { return bit_cast<double>(a); }
        VX_INLINE static U iadd(const U& a, const U& b) noexcept { return a + b; }
        VX_INLINE static U isub(const U& a, const U& b) noexcept { return a - b; }
        VX_INLINE static U iand(const U& a, const U& b) noexcept { return a & b; }
        VX_INLINE static U ior(const U& a, const U& b) noexcept { return a | b; }
        VX_INLINE static U ishl(const U& a, int s) noexcept { return a << s; }
        VX_INLINE static U ishr(const U& a, int s) noexcept { return a >> s; }
        /// `a < b ? t : f` on bits.
        VX_INLINE static U select_bits_lt(const V& a, const V& b, const U& t, const U& f) noexcept {
            return select(a < b, t, f);
        }
        /// Whether every lane has `a < b` as a signed 64-bit integer. Like `any_lt`, only for skipping work whose
        /// result every lane would discard: a tracing backend may return false.
        VX_INLINE static bool all_bits_slt(const U& a, const U& b) noexcept {
            return all_of(bit_cast<std::int64_t>(a) < bit_cast<std::int64_t>(b));
        }
        /// The top twelve bits of `a`, as a signed integer, as a double: `(int64) a >> 52`, which is the exponent
        /// exponent k that `log_family` reads off the bits of x minus the cell offset. Exact. Written as k + 1075 in
        /// the low bits (never negative for a positive finite x), turned into a double through 2^52 and corrected: for
        /// a lane of any other kind (negative x: k below -1075) it is off by 4096, which `log_family` replaces. On
        /// AVX-512 two instructions, an arithmetic shift and `vcvtqq2pd`, where the four of the generic form are on the
        /// critical path of the logarithm.
        VX_INLINE static V top12_to_double(const U& a) noexcept {
#if VX_HAS_AVX512
            if constexpr (std::is_same_v<Abi, abi::Avx512>) {
                return V::from_register(_mm512_cvtepi64_pd(_mm512_srai_epi64(a.data, 52)));
            } else
#endif
            {
                const U kb = (a + kbits<1075ULL << 52>()) >> 52;
                return bit_cast<double>(kb + kbits<0x4330000000000000ULL>()) - V(0x1p52 + 1075.0);
            }
        }
        /// Whether every lane is in [DBL_MIN, DBL_MAX], a positive normal number. Like `any_lt`, only for skipping work
        /// whose result every lane would discard. As bits: bits(x) + 0x7ff0000000000000 (wrapping), as a signed
        /// integer, is below -2^53 = 0xffe0000000000000 for exactly those x (INT64_MIN for DBL_MIN, 0xffdfffffffffffff
        /// for DBL_MAX); zeros and subnormals come out as large positive numbers, negative numbers from -2^52 up
        /// through the positive range, infinities and NaNs from -2^53 up. On AVX-512 `vfpclasspd` names the other
        /// classes (NaN, +-0, +-inf, subnormal, negative) in one instruction, and the mask register is tested directly.
        VX_INLINE static bool all_normal_positive(const V& x) noexcept {
#if VX_HAS_AVX512
            if constexpr (std::is_same_v<Abi, abi::Avx512>) {
                return _mm512_fpclass_pd_mask(x.data, 0xFF) == 0;
            } else
#endif
                return all_bits_slt(to_bits(x) + kbits<0x7ff0000000000000ULL>(), kbits<0xffe0000000000000ULL>());
        }
        /// `table[i]` in every lane, `i` in [0, size of the table) (the same caution as `lookup`).
        VX_INLINE static U lookup_bits(const std::uint64_t* table, const U& i) noexcept {
            return bit_cast<std::uint64_t>(gather(reinterpret_cast<const double*>(table), i));
        }
        /// `lo = table[i]` and `hi = table[i + 1]` in every lane, `i` the element index in the bits of the lane (a
        /// table of entries of two doubles takes `2 * entry`): the loads of `lookup_pair` without the detour of the
        /// index through a double, so a table of any size costs two loads and two shuffles per lane pair, no gather
        /// instruction (and, through memory, a chain of 20 cycles that a table of eight entries in registers does not
        /// have: `lookup8_bits`). An `i` with `i + 1` outside the table reads outside it: the caller keeps every lane
        /// in range, also the lanes whose result it discards.
        VX_INLINE static void lookup_pair_bits(const double* table, const U& i, V& lo, V& hi) noexcept {
            const auto r = gather_adjacent(table, i);
            lo = r.lo;
            hi = r.hi;
        }
        /// `table[i & 7]` in every lane for a table of eight entries: read from registers, never a gather
        /// (`lookup_bits` is a gather, for the tables that only a rare lane reads); an exact selection, the same bits
        /// on every ABI.
        VX_INLINE static U lookup8_bits(const std::uint64_t* table, const U& i) noexcept {
            return bit_cast<std::uint64_t>(lookup8(reinterpret_cast<const double*>(table), i));
        }
    };

    static_assert(ArithBackend<BatchOps<abi::Scalar>>);
    static_assert(ArithBackend<BatchOps<abi::Native>>);

} // namespace math::kernels
VX_TARGET_END
