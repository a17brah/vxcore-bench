#pragma once

/// The math kernels, each written once against an arithmetic backend `B`: a value type `B::val` and a small set of
/// primitive operations (the `ArithBackend` concept). `BatchOps<Abi>` (batch_ops.hpp) runs them on a batch of any
/// width, one lane included, so a `double` and every lane of every batch execute the same sequence of IEEE operations
/// and get the same bits. (Vector runs the same bodies on a tracing backend whose values are graph nodes, which is how
/// its code generator emits them; nothing of the kind is built here.)
///
/// Rules for a kernel: a product that feeds a sum is written `b.fma`, never `b.add(b.mul(..), ..)` unless two
/// roundings are meant; no branch on a value, only `b.select_lt` (`any_lt` and `all_bits_slt` may skip work whose
/// result every lane discards, never choose a result); constants come from `poly_coeffs.hpp` and the headers beside
/// it that tools/ref/gen_*.py write.
///
/// The kernels began as Vector's (include/vector/math/detail/kernels/transcendental_core.hpp at 6871d591) and have all
/// been rewritten since, for speed and then accuracy; none gives Vector's bits any more. Where a kernel comes from an
/// established library, its comment says so: ARM's optimized-routines (`exp`, `log`, `expm1`, `sinh`, `tanh`, `asin`,
/// `acos`), SLEEF (`sin`, `cos`, `tan` and the `rempi` reduction), FreeBSD's msun (the far tails of `erfc` and
/// `normal_cdf`, `poly::erf_fdlibm_`) and Giles (the wide path of `normal_inv` and `erfinv`: one polynomial in
/// -log(1 - x^2), see `normal_inv_wide_core`; their main path is a polynomial per piece of Q, `normal_inv_core`).

#include "vx/math/kernels/poly_coeffs.hpp"
#include "vx/math/kernels/asin_coeffs.hpp"
#include "vx/math/kernels/atan_coeffs.hpp"
#include "vx/math/kernels/cbrt_coeffs.hpp"
#include "vx/math/kernels/gauss_tables.hpp"
#include "vx/math/kernels/log_coeffs.hpp"
#include "vx/math/kernels/ninv_coeffs.hpp"
#include "vx/math/kernels/pow_tables.hpp"
#include "vx/math/kernels/ninv_rows.hpp"
#include "vx/math/kernels/expfam_coeffs.hpp"
#include "vx/math/kernels/trig_fast_coeffs.hpp"
#include "vx/math/kernels/rempi_table.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <cstddef>
#include <iterator>
#include <limits>
#include <type_traits>
#include <utility>

VX_TARGET_BEGIN
namespace math::kernels {


    /// Constants of one kernel (or of a few that share them), as scalars and as rows of four copies. `B::pool(p)(i)` is
    /// the constant `i` as a vector. On `abi::Avx2` the row is loaded from memory through a pointer the compiler cannot
    /// see through, so that a constant is a memory operand of the instruction that uses it (`vfmadd231pd ymm, ymm,
    /// [rax + 32 i]`): a splat that the compiler can see is always materialised as `vbroadcastsd ymm, m64`, an extra
    /// instruction (and a register) for every constant, which costs a Cascade Lake about 14% of a sin. On the other ABIs
    /// (a scalar, or 512 bits, where `{1to8}` is a memory operand already) it is the scalar `s[i]`, a plain constant.
    /// The rows are packed (32 bytes each, two to a cache line): with a row per cache line the loads of a short kernel were
    /// a few percent slower on Golden Cove and Zen 4 than the broadcasts they replace (more lines to touch, and more chances
    /// that a load follows a store whose address agrees in the low twelve bits). A short kernel with few constants is still
    /// faster with broadcasts on AVX2: `exp2` (nine constants) has none (CI, median margin over the faster of SVML and
    /// libmvec: +38 with broadcasts against +36 with the pool on new Intel, +37 against +29 on Zen 4 and 5). For sin, cos,
    /// tan, sinh and cosh the pool wins on every CPU measured: without it sin, cos and tan lose 10, 14 and 9 points on new
    /// Intel, and sinh and cosh 13 and 15 points on Zen 4 and 5.
    template<std::size_t N>
    struct alignas(64) ConstPool {
        alignas(32) double w[N][4] = {};
        double s[N] = {};
        constexpr explicit ConstPool(const double (&a)[N]) {
            for (std::size_t i = 0; i < N; ++i) {
                s[i] = a[i];
                for (std::size_t j = 0; j < 4; ++j) w[i][j] = a[i];
            }
        }
    };

    /// Arithmetic backend: a value type `val` plus primitive ops; `select_lt(a,b,t,f)` is branchless `(a<b)?t:f`.
    template<typename B>
    concept ArithBackend = requires(B b, typename B::val v, typename B::val& vref, double c,
                                    const double* table, const ConstPool<1>& pool_probe) {
        typename B::val;
        { b.k(c) }                  -> std::same_as<typename B::val>;
        { b.mul(v, v) }             -> std::same_as<typename B::val>;
        { b.add(v, v) }             -> std::same_as<typename B::val>;
        { b.sub(v, v) }             -> std::same_as<typename B::val>;
        { b.div(v, v) }             -> std::same_as<typename B::val>;
        { b.neg(v) }                -> std::same_as<typename B::val>;
        { b.abs(v) }                -> std::same_as<typename B::val>;
        { b.sqrt(v) }               -> std::same_as<typename B::val>;
        { b.floor(v) }              -> std::same_as<typename B::val>;
        { b.copysign(v, v) }        -> std::same_as<typename B::val>;
        { b.fma(v, v, v) }          -> std::same_as<typename B::val>;
        { b.min(v, v) }             -> std::same_as<typename B::val>;   // vminpd: `a < c ? a : c`, a NaN gives the second
        { b.max(v, v) }             -> std::same_as<typename B::val>;   // vmaxpd: `a > c ? a : c`, a NaN gives the second
        { b.round_nearest(v) }      -> std::same_as<typename B::val>;
        { b.pow2(v) }               -> std::same_as<typename B::val>;
        { b.scale2(v, v) }          -> std::same_as<typename B::val>;   // v 2^n for an integer-valued n: `v * pow2(n)`
        { b.select_lt(v, v, v, v) } -> std::same_as<typename B::val>;
        { b.select_sign(b.to_bits(v), v, v) } -> std::same_as<typename B::val>;   // sign bit of the first set ? t : f
        { b.lookup(table, v) }      -> std::same_as<typename B::val>;   // table[i] for an integer-valued i in [0, size)
        { b.any_lt(v, v) }          -> std::convertible_to<bool>;       // some lane has a < c (skips dead work only)
        b.frexp_parts(v, vref, vref);   // void: m in [0.5,1), e = exponent
        b.swap_sign(b.to_bits(v), v, v, vref, vref);   // void: first = sign bit set ? b : a, second = the other
        // The bits of a double as a 64-bit unsigned integer (wrapping arithmetic, logical shifts).
        typename B::bits;
        { b.template kbits<std::uint64_t{}>() } -> std::same_as<typename B::bits>;   // the constant C in every lane
        { b.to_bits(v) }            -> std::same_as<typename B::bits>;
        { b.from_bits(b.to_bits(v)) } -> std::same_as<typename B::val>;
        { b.iadd(b.to_bits(v), b.to_bits(v)) } -> std::same_as<typename B::bits>;
        { b.isub(b.to_bits(v), b.to_bits(v)) } -> std::same_as<typename B::bits>;
        { b.iand(b.to_bits(v), b.to_bits(v)) } -> std::same_as<typename B::bits>;
        { b.ior(b.to_bits(v), b.to_bits(v)) } -> std::same_as<typename B::bits>;
        { b.ishl(b.to_bits(v), 1) } -> std::same_as<typename B::bits>;
        { b.ishr(b.to_bits(v), 1) } -> std::same_as<typename B::bits>;
        { b.select_bits_lt(v, v, b.to_bits(v), b.to_bits(v)) } -> std::same_as<typename B::bits>;
        { b.lookup_bits(static_cast<const std::uint64_t*>(nullptr), b.to_bits(v)) } -> std::same_as<typename B::bits>;
        { b.all_bits_slt(b.to_bits(v), b.to_bits(v)) } -> std::convertible_to<bool>;   // every lane a < c, as signed integers
        { b.top12_to_double(b.to_bits(v)) } -> std::same_as<typename B::val>;   // (int64) bits >> 52, as a double
        { b.all_normal_positive(v) } -> std::convertible_to<bool>;      // every lane in [DBL_MIN, DBL_MAX] (skips dead work only)
        b.lookup_pair(table, v, vref, vref);   // void: lo = table[2 i], hi = table[2 i + 1], integer-valued i in range
        b.lookup_pair_bits(table, b.to_bits(v), vref, vref);   // void: lo = table[i], hi = table[i + 1], i the bits of a lane, in range
        { b.lookup8_bits(static_cast<const std::uint64_t*>(nullptr), b.to_bits(v)) } -> std::same_as<typename B::bits>;  // table[i & 7]: eight entries from registers, no gather
        // element j = table[row 2^1 + j] for the row in the low dword of the bits, limited to the last of 1 rows
        { b.template lookup_rows<2, 1u, 1>(table, b.to_bits(v)) } -> std::same_as<std::array<typename B::val, 2>>;
        { b.pool(pool_probe)(std::size_t{}) } -> std::same_as<typename B::val>;   // constant i of a `ConstPool`, see there
        { B::zmm } -> std::convertible_to<bool>;   // 512-bit operations exist (reduce16, lookup16, lookup16_bits, getmant75, getexp, scale_floor, nabs, fma_rz), AVX-512 only
    };

    /// The integer constant `C` as bits in every lane. `C` is a template argument so that a backend can load it from
    /// memory: a constant built in a general register costs two uops on port 5 every time a kernel that is not
    /// inlined rebuilds it, up to a quarter of the time of a logarithm (`Prims::splat_const`, `detail::ConstBits`).
    template<std::uint64_t C, class B>
    [[nodiscard]] VX_INLINE typename B::bits kbits(const B& b) {
        return b.template kbits<C>();
    }

    // `add(v, k(-c))` stands for `sub(v, k(c))` (bit-identical; the emitter has no constant-operand sub).
    // Special values (NaN, infinities, zeros, arguments outside the domain) are handled by selects at the end of each
    // core, so they never change the result of an ordinary argument.

    /// `1` where `a < c`, else `0` (NaN gives 0): a number usable as a flag in sums and in `select_lt(0.5, flag, ..)`.
    template<ArithBackend B>
    VX_INLINE typename B::val flag_lt(B b, typename B::val a, typename B::val c) {
        return b.select_lt(a, c, b.k(1.0), b.k(0.0));
    }
    /// `1` where `v` is NaN, else `0`.
    template<ArithBackend B>
    VX_INLINE typename B::val flag_nan(B b, typename B::val v) {
        const auto inf = b.k(std::numeric_limits<double>::infinity());
        // v < inf: finite or -inf. Otherwise +inf (which exceeds DBL_MAX) or NaN.
        return b.select_lt(v, inf, b.k(0.0), b.select_lt(b.k(std::numeric_limits<double>::max()), v, b.k(0.0), b.k(1.0)));
    }

    /// NaN where `x` is NaN (NaN in, NaN out), else `r`.
    template<ArithBackend B>
    VX_INLINE typename B::val keep_nan(B b, typename B::val x, typename B::val r) {
        return b.select_lt(b.k(0.5), flag_nan<B>(b, x), b.add(x, x), r);
    }
    /// `x` itself where `x` is +0 or -0, else `r`: for the functions with f(+-0) = +-0.
    template<ArithBackend B>
    VX_INLINE typename B::val keep_zero(B b, typename B::val x, typename B::val r) {
        return b.select_lt(b.abs(x), b.k(std::numeric_limits<double>::denorm_min()), x, r);
    }
    /// The C results of a logarithm outside (0, inf): log(+-0) = -inf, log(x < 0) = NaN, log(+inf) = +inf, NaN kept.
    template<ArithBackend B>
    VX_INLINE typename B::val log_specials(B b, typename B::val x, typename B::val r) {
        r = b.select_lt(b.k(0.0), x, r, b.k(-std::numeric_limits<double>::infinity()));
        r = b.select_lt(x, b.k(0.0), b.k(std::numeric_limits<double>::quiet_NaN()), r);
        r = b.select_lt(b.k(std::numeric_limits<double>::max()), x, x, r);
        return keep_nan<B>(b, x, r);
    }
    /// A subnormal `x` scaled into the normal range for `frexp_parts`, which reads the exponent field: x 2^54, with
    /// 54 to take off the exponent. Other values are left alone (times 1, minus 0: exact).
    template<ArithBackend B>
    VX_INLINE void unsubnormal(B b, typename B::val x, typename B::val& xs, typename B::val& shift) {
        const auto sub = b.k(std::numeric_limits<double>::min());
        xs    = b.mul(x, b.select_lt(b.abs(x), sub, b.k(0x1p54), b.k(1.0)));
        shift = b.select_lt(b.abs(x), sub, b.k(54.0), b.k(0.0));
    }


    /// `v * 2^n` for an integer-valued `n` in [-2044, 2046], as two exact multiplications: a single power of two
    /// would flush to zero where the true result is subnormal, and overflow one binade early.
    template<ArithBackend B>
    VX_INLINE typename B::val scale_pow2(B b, typename B::val v, typename B::val n) {
        const auto n1 = b.round_nearest(b.mul(n, b.k(0.5)));
        const auto n2 = b.sub(n, n1);
        return b.scale2(b.scale2(v, n1), n2);
    }

    /// c[0] x^(n-1) + ... + c[n-1] by Horner's rule with one explicit fma per step: the highest degree first.
    template<ArithBackend B>
    VX_INLINE typename B::val horner(B b, typename B::val x, const double* c, std::size_t n) {
        auto r = b.k(c[0]);
        for (std::size_t i = 1; i < n; ++i)
            r = b.fma(r, x, b.k(c[i]));
        return r;
    }
    template<ArithBackend B, std::size_t N>
    VX_INLINE typename B::val horner(B b, typename B::val x, const double (&c)[N]) {
        // Unrolled by construction: a loop of a few iterations is not always unrolled by the compiler, and a chain of fmas
        // with a loop counter and a table load per step is slower than the chain.
        auto r = b.k(c[0]);
        [&]<std::size_t... I>(std::index_sequence<I...>) { ((r = b.fma(r, x, b.k(c[I + 1]))), ...); }(
                std::make_index_sequence<N - 1>{});
        return r;
    }

    /// The same polynomial as `horner`, as Horner's rule in x2 = x^2 over the pairs c[i] x + c[i+1]: the pairs are
    /// independent and the chain of fmas is half as long, which a throughput-bound loop feels (the scheduler holds too
    /// few waiting operations to overlap a chain of ten), at the number of operations of `horner` (n - 1 fmas).
    /// A different rounding from `horner`'s, so a different polynomial in the last bit.
    template<ArithBackend B, std::size_t N>
    VX_INLINE typename B::val horner_pairs(B b, typename B::val x, typename B::val x2, const double (&c)[N]) {
        std::size_t i = 0;
        auto acc = b.k(0.0);
        if constexpr (N % 2 == 0) {
            acc = b.fma(b.k(c[0]), x, b.k(c[1]));
            i   = 2;
        } else {
            acc = b.k(c[0]);
            i   = 1;
        }
        for (; i < N; i += 2)
            acc = b.fma(acc, x2, b.fma(b.k(c[i]), x, b.k(c[i + 1])));
        return acc;
    }

    /// `horner` and `horner_pairs` over the rows [First, First + N) of a `ConstPool` view `kp` (`B::pool`): the same fmas in
    /// the same order, so the same bits, with the coefficients read as the pool gives them.
    template<std::size_t First, std::size_t N, ArithBackend B, class P>
    VX_INLINE typename B::val horner_k(B b, const P& kp, typename B::val x) {
        auto r = kp(First);
        [&]<std::size_t... I>(std::index_sequence<I...>) { ((r = b.fma(r, x, kp(First + I + 1))), ...); }(
                std::make_index_sequence<N - 1>{});
        return r;
    }
    template<std::size_t First, std::size_t N, ArithBackend B, class P>
    VX_INLINE typename B::val horner_pairs_k(B b, const P& kp, typename B::val x, typename B::val x2) {
        constexpr std::size_t base = (N % 2 == 0) ? 2 : 1;      // coefficients taken before the pairs
        auto acc = (N % 2 == 0) ? b.fma(kp(First), x, kp(First + 1)) : kp(First);
        [&]<std::size_t... J>(std::index_sequence<J...>) {
            ((acc = b.fma(acc, x2, b.fma(kp(First + base + 2 * J), x, kp(First + base + 2 * J + 1)))), ...);
        }(std::make_index_sequence<(N - base) / 2>{});
        return acc;
    }

    /// `s + e = a + c` exactly, `s` the rounded sum (Knuth's TwoSum: no condition on the sizes of `a` and `c`).
    template<ArithBackend B>
    VX_INLINE void two_sum(B b, typename B::val a, typename B::val c, typename B::val& s, typename B::val& e) {
        s = b.add(a, c);
        const auto bb = b.sub(s, a);
        e = b.add(b.sub(a, b.sub(s, bb)), b.sub(c, bb));
    }

    /// e^(r + rl) = h + l for |r| <= 0.36 and |rl| <= 2^-40: `h` is `1 + r` rounded and `l` holds everything else, so
    /// `h + l` is e^(r + rl) with an error of a few hundredths of an ULP before that last addition.
    ///
    /// e^r = 1 + r + r^2 q(r), q the Taylor polynomial of degree 11 (truncation below 0.05 ULP on this interval),
    /// evaluated in Estrin form: its rounding errors are scaled by r^2 <= 0.13 and do not matter.
    template<ArithBackend B>
    VX_INLINE void exp_reduced(B b, typename B::val r, typename B::val rl, typename B::val& h, typename B::val& l) {
        namespace E = poly::exp_;
        const auto r2 = b.mul(r, r);
        const auto r4 = b.mul(r2, r2);
        const auto r8 = b.mul(r4, r4);
        const auto a0 = b.fma(b.k(E::C3), r, b.k(E::C2));
        const auto a1 = b.fma(b.k(E::C5), r, b.k(E::C4));
        const auto a2 = b.fma(b.k(E::C7), r, b.k(E::C6));
        const auto a3 = b.fma(b.k(E::C9), r, b.k(E::C8));
        const auto a4 = b.fma(b.k(E::C11), r, b.k(E::C10));
        const auto a5 = b.fma(b.k(E::C13), r, b.k(E::C12));
        const auto b0 = b.fma(a1, r2, a0);
        const auto b1 = b.fma(a3, r2, a2);
        const auto b2 = b.fma(a5, r2, a4);
        const auto q  = b.fma(b2, r8, b.fma(b1, r4, b0));
        h = b.add(b.k(1.0), r);
        const auto dropped = b.sub(r, b.sub(h, b.k(1.0)));       // exact: what `1 + r` lost
        const auto l0 = b.fma(r2, q, dropped);
        // e^(r + rl) = e^r (1 + rl) up to rl^2: the low part of the argument enters scaled by e^r.
        l = b.fma(b.add(h, l0), rl, l0);
    }

    /// e^(x + xlo) = (h + l) 2^n for |x| < 1e4 and |xlo| <= 2^-40. `xlo` is the part of the exponent the caller could
    /// not put into `x`, typically the rounding error of a product: without it that error is multiplied by |x|.
    template<ArithBackend B>
    VX_INLINE void exp_pair(B b, typename B::val x, typename B::val xlo, typename B::val& h, typename B::val& l, typename B::val& n) {
        n = b.round_nearest(b.mul(x, b.k(poly::k_log2e)));
        const auto rh = b.fma(n, b.k(-poly::k_ln2_hi), x);       // exact: ln2_hi has 17 significant bits
        const auto r  = b.fma(n, b.k(-poly::k_ln2_lo), rh);
        const auto rl = b.add(b.fma(n, b.k(-poly::k_ln2_lo), b.sub(rh, r)), xlo);   // what `r` lost, plus xlo
        exp_reduced<B>(b, r, rl, h, l);
    }

    /// The slow arm of `exp_core` and `exp2_core`, for the lanes with |x| beyond `limit` (where 2^(n/8) no longer fits
    /// the bits of a normal number with room for the factor 1 + y): s (1 + y) as (s2 (1 + y)) s1 with s = s1 s2, s1 =
    /// 2^769 (n > 0) or 2^-767 (n <= 0); the integer arithmetic wraps and s2 lands in range. |n| > `far` is +inf or +0
    /// (also for +-inf), a NaN lane keeps the NaN of `out`. `sbits` are the bits of s; `n` carries the sign of the
    /// exponent. Returns `out` with those lanes replaced.
    template<ArithBackend B>
    VX_INLINE typename B::val exp_beyond(B b, typename B::val y, typename B::bits sbits, typename B::val n,
                                         typename B::val ax, double limit, double far, typename B::val out) {
        // 0x6000..., 0x7000... and 0x3010... are the bits of the doubles 2^513, 2^769 and 2^-254. Written as those, they
        // add no integer constant to a function whose size decides whether a caller's loop inlines it (the arm itself
        // runs rarely, so how its constants are loaded does not matter).
        const auto lo   = b.select_bits_lt(b.k(0.0), n, kbits<0>(b), b.to_bits(b.k(0x1p513)));
        const auto s1   = b.from_bits(b.isub(b.to_bits(b.k(0x1p769)), lo));
        const auto s2   = b.from_bits(b.iadd(b.isub(sbits, b.to_bits(b.k(0x1p-254))), lo));
        const auto huge = b.mul(s1, s1);
        const auto edge = b.mul(b.fma(y, s2, s2), s1);
        return b.select_lt(b.k(limit), ax, b.select_lt(b.k(far), b.abs(n), huge, edge), out);
    }

    /// e^x, max error 1.01 ULP (measured, 2 000 000 points per interval). Overflows to +inf above ln(DBL_MAX) =
    /// 709.78..., underflows gradually and is +0 below -745.14. exp(NaN) is NaN, exp(+inf) is +inf, exp(-inf) is +0.
    ///
    /// The design of ARM's optimized-routines (MIT, math/aarch64/advsimd/exp.c) with a table small enough for
    /// registers: x = n ln2/8 + r, |r| <= ln2/16, e^x = 2^(n/8) e^r. 2^(n/8) comes from the eight values 2^(i/8)
    /// (expfam_coeffs.hpp), read from registers by `lookup8_bits` (a gather, as ARM's 128 entries need, costs as much
    /// as the rest of this function on the CPUs this library runs on), with the exponent n >> 3 added to the bits;
    /// e^r - 1 = r + r^2 g(r), g of degree 5 (0.03 x 2^-53 relative error). The result is s + s (e^r - 1), one
    /// rounding: the error is the table's half ULP, the final rounding and a little more.
    ///
    /// Up to |x| = 704 the exponent fits the bits of s. Beyond, `exp_beyond` splits s into s1 s2 so that neither
    /// overflows nor underflows early; that path runs only when some lane needs it.
    template<ArithBackend B>
    VX_INLINE typename B::val exp_core(B b, typename B::val x) {
        namespace E = poly::expfam;
        const auto shift = b.k(0x1.8p52);
        const auto z     = b.fma(x, b.k(0x1.71547652b82fep3), shift);   // x 8/ln2 + 1.5 2^52: n in the low bits
        const auto u     = b.to_bits(z);
        const auto n     = b.sub(z, shift);                             // round(x 8/ln2), exact
        auto r = b.fma(n, b.k(-0x1.62e42fefa39efp-4), x);               // ln2/8 in two parts
        r      = b.fma(n, b.k(-0x1.abc9e3b39803fp-59), r);
        const auto r2    = b.mul(r, r);
        const auto y     = b.fma(r2, horner_pairs<B>(b, r, r2, E::exp_g), r);      // e^r - 1
        const auto sbits = b.iadd(b.lookup8_bits(E::exp_table8, u), b.ishl(u, 49));
        const auto s     = b.from_bits(sbits);                          // 2^(n/8) while |x| <= 704
        auto out = b.fma(s, y, s);
        // NaN: |x| > 704 fails and the arithmetic above already gave NaN.
        const auto ax = b.abs(x);
        if (b.any_lt(b.k(704.0), ax)) out = exp_beyond<B>(b, y, sbits, n, ax, 704.0, 1280.0 * 8, out);
        return out;
    }

    /// The fast arm of `exp2_core` (right for |x| <= 1022 in every lane; the parts `exp_beyond` needs are returned too).
    template<ArithBackend B>
    VX_INLINE typename B::val exp2_fast(B b, typename B::val x, typename B::val& y, typename B::bits& sbits, typename B::val& n) {
        namespace E = poly::expfam;
        const auto shift = b.k(0x1.8p49);                               // 1.5 2^52 / 8: the sum has an ulp of 1/8
        const auto z     = b.add(x, shift);
        const auto u     = b.to_bits(z);                                // 8 x rounded, in its low bits
        n                = b.sub(z, shift);                             // exact: the multiple of 1/8 nearest to x
        const auto r     = b.sub(x, n);                                 // exact, |r| <= 1/16
        y                = b.mul(horner_pairs<B>(b, r, b.mul(r, r), E::exp2_g), r);        // 2^r - 1
        sbits            = b.iadd(b.lookup8_bits(E::exp_table8, u), b.ishl(u, 49));
        const auto s     = b.from_bits(sbits);                          // 2^n while |x| <= 1022
        return b.fma(s, y, s);
    }
    /// 2^x of a vector with a lane beyond 1022, out of line and cold (see `sin_wide`).
    template<ArithBackend B>
    [[gnu::noinline, gnu::cold]] typename B::val exp2_wide(B b, typename B::val x, typename B::val ax) {
        typename B::val y, n;
        typename B::bits sbits;
        const auto out = exp2_fast<B>(b, x, y, sbits, n);
        return exp_beyond<B>(b, y, sbits, n, ax, 1022.0, 1280.0, out);
    }

    /// Row numbers of `exp2z_pool`, the constants of `exp2_zmm`: the rounding constant 1.5 2^48 (an ulp of 1/16), the six
    /// coefficients of `exp2_g_v4` and 1/32.
    namespace exp2z_k {
        inline constexpr std::size_t shift = 0, g = 1, cell = 7, count = 8;
    }
    inline constexpr auto exp2z_pool = [] {
        double a[exp2z_k::count] = {};
        a[exp2z_k::shift] = 0x1.8p48;
        for (std::size_t i = 0; i < 6; ++i) a[exp2z_k::g + i] = poly::expfam::exp2_g_v4[i];
        a[exp2z_k::cell] = 0x1p-5;
        return ConstPool<exp2z_k::count>(a);
    }();

    /// 2^x on AVX-512 (`B::zmm`), after SVML's `exp2` there: x = n/16 + r with n = round(16 x) and the remainder r = x - n/16,
    /// |r| <= 1/32, from one `vreducepd` (exact); j = n mod 16 is the low four bits of x + 1.5 2^48; 2^(j/16) comes from a
    /// table of sixteen doubles in two registers (`vpermi2pd`); 2^r = 1 + r g(r), g of degree 5 (0.1 x 2^-53), with the one
    /// rounding in sc + (sc r) g; and 2^k, k = floor(n/16) = floor(x + 1/32) (the tie of the rounding goes the same way
    /// on both sides), by `vscalefpd`, which also does the overflow (+inf), the gradual underflow and +0. So no lane takes a
    /// different path and nothing is guarded: twelve vector operations, against twenty-one of the general form (the 8-entry
    /// table of `exp2_fast`, an exponent that must fit the bits of the table entry and so a guard on |x| and a second
    /// function). The table entry is rounded (up to 0.5 ULP) and so is the result of the `fma`, and `vscalefpd` rounds a
    /// subnormal result once more: the error is that of the table plus one rounding, 1.07 ULP (measured, 1 000 000 points
    /// per interval), where `exp2_fast` has 1.06 (1.02 in most of its range). +-inf, NaN, the integers (r = 0, 2^0 = 1) and a tiny x of either sign (r = x, the sum
    /// 1 + x g rounds to 1) are exact, as in the general form. The two forms agree to 3 ULP, not to the bit.
    template<ArithBackend B>
    VX_INLINE typename B::val exp2_zmm(B b, typename B::val x) {
        namespace E = poly::expfam;
        namespace K = exp2z_k;
        const auto kp = b.pool(exp2z_pool);
        const auto r  = b.reduce16(x);
        const auto t  = b.add(x, kp(K::shift));
        const auto sc = b.lookup16(E::exp2_table16, b.to_bits(t));
        const auto g  = horner_k<K::g, 6>(b, kp, r);
        return b.scale_floor(b.fma(b.mul(sc, r), g, sc), b.add(x, kp(K::cell)));
    }

    /// 2^x, max error 1.02 ULP (measured, 2 000 000 points per interval). Overflows to +inf from 1024, underflows
    /// gradually and is +0 below -1075; 2^x of an integer x is exact. NaN gives NaN.
    ///
    /// The design of `exp_core`: x = n/8 + r, |r| <= 1/16, where n/8 is x rounded to a multiple of 1/8 by adding 1.5
    /// 2^49 (so r = x - n/8 is exact, and no ln2 enters), 2^x = 2^(n/8) (1 + y) with y = 2^r - 1 = r g(r), g of degree
    /// 6 (expfam_coeffs.hpp, 0.04 x 2^-53 relative to the result). One rounding in the result, s + s y; the table of
    /// `exp_core` gives 2^(n/8).
    ///
    /// Up to |x| = 1022 the exponent fits the bits of s, and the product s (1 + y) may be subnormal at the low end
    /// (one fma rounding, correct). Beyond, `exp_beyond`, behind `any_lt`.
    template<ArithBackend B>
    VX_INLINE typename B::val exp2_core(B b, typename B::val x) {
        if constexpr (B::zmm) {
            return exp2_zmm<B>(b, x);
        } else {
            // NaN: |x| > 1022 fails and the arithmetic of the fast arm already gives NaN.
            const auto ax = b.abs(x);
            if (b.any_lt(b.k(1022.0), ax)) [[unlikely]]
                return exp2_wide<B>(b, x, ax);
            typename B::val y, n;
            typename B::bits sbits;
            return exp2_fast<B>(b, x, y, sbits, n);
        }
    }

    /// One level of Estrin's scheme: the pairs v[2 i] + v[2 i + 1] x (an odd last element passes through).
    template<ArithBackend B, std::size_t M>
    VX_INLINE auto estrin_level(B b, const std::array<typename B::val, M>& v, typename B::val x) {
        constexpr std::size_t H = (M + 1) / 2;
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<typename B::val, H>{
                    (2 * I + 1 < M ? b.fma(v[(2 * I + 1 < M) ? 2 * I + 1 : 0], x, v[2 * I]) : v[2 * I])...};
        }(std::make_index_sequence<H>{});
    }
    /// c[0] + c[1] x + ... + c[N-1] x^(N-1) (N <= 16) in Estrin's scheme, for the powers x2 = x^2, x4 = x^4, x8 = x^8
    /// given by the caller (who needs them for other things too): N - 1 fmas like Horner's rule, in a chain of depth
    /// log2(N) + 1 instead of N - 1, so that a throughput-bound loop finds independent work between the fmas.
    template<ArithBackend B, std::size_t N>
    VX_INLINE typename B::val estrin(B b, typename B::val x, typename B::val x2, typename B::val x4, typename B::val x8,
                                     const double (&c)[N]) {
        static_assert(N >= 2 && N <= 16);
        constexpr std::size_t H = (N + 1) / 2;
        auto l0 = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<typename B::val, H>{(2 * I + 1 < N ? b.fma(b.k(c[(2 * I + 1 < N) ? 2 * I + 1 : 0]), x, b.k(c[2 * I]))
                                                                 : b.k(c[2 * I]))...};
        }(std::make_index_sequence<H>{});
        auto l1 = estrin_level<B>(b, l0, x2);
        if constexpr (H == 1) {
            return l0[0];
        } else if constexpr (l1.size() == 1) {
            return l1[0];
        } else {
            auto l2 = estrin_level<B>(b, l1, x4);
            if constexpr (l2.size() == 1) {
                return l2[0];
            } else {
                auto l3 = estrin_level<B>(b, l2, x8);
                static_assert(l3.size() == 1);
                return l3[0];
            }
        }
    }

    /// {invc, logc} of every cell of `poly::log_tab::g128` in the base `C`, interleaved: the table that `log_tab_impl`
    /// reads one 16-byte entry of per lane.
    template<class C>
    struct log_pairs {
        using S = poly::log_tab::g128;
        static constexpr std::size_t cells = std::size_t{1} << S::logn;
        static constexpr std::array<double, 2 * cells> make() {
            std::array<double, 2 * cells> a{};
            for (std::size_t i = 0; i < cells; ++i) {
                a[2 * i]     = std::bit_cast<double>(S::invc[i]);
                a[2 * i + 1] = std::bit_cast<double>(C::logc[i]);
            }
            return a;
        }
        alignas(64) static constexpr std::array<double, 2 * cells> tab = make();
    };

    /// The base of a logarithm: the constants of `poly::log_tab` and `poly::log_gm` that go with it.
    enum class LogBase { Ln, Log2, Log10, Half };
    template<class S, LogBase L>
    using log_constants = std::conditional_t<L == LogBase::Ln, typename S::Ln,
                          std::conditional_t<L == LogBase::Log2, typename S::Log2,
                          std::conditional_t<L == LogBase::Log10, typename S::Log10, typename S::Half>>>;

    /// log(x + c) in the base `L` for a positive normal `x`, where c is the part of the argument that rounding left out
    /// of `x` (only read when `Corr` is set, and then no larger than half an ULP of x; `log1p_core` and the hyperbolic
    /// functions are the users). `shift` is subtracted from the binary exponent (the slow path of `log_family` uses it
    /// for a subnormal `x` scaled up by 2^54). For any other `x` the value is finite garbage, to be replaced by the
    /// caller.
    ///
    /// The design of ARM's optimized-routines `log` (MIT, math/log.c). There is no division. x = z 2^k and z in one of
    /// 2^S::logn cells of [0.7, 1.42) by the integer difference of the bits of x and of `S::off` (k in the top twelve
    /// bits, the cell in the bits below: no conversion, no comparison); log z = log c + log1p(r) with r = z invc - 1
    /// (one fma; exact in the cell of 1, where invc = 1), log1p(r) = r + r^2 q(r), q in Estrin form (poly::log_tab,
    /// gen_log_coeffs.py). The result is ((k K + log c) + r) + r^2 q, the last step one fma: in the cell of 1 with k = 0
    /// it is r + r^2 q, one rounding. K = log_b 2 and 1 / ln b enter as one double each: the part below them is 0.3 of
    /// 2^-53 of the result at the most (it costs about 0.3 ULP, for the large arguments, where k K is the result, and a
    /// second fma on the chain).
    ///
    /// 128 cells and a polynomial of degree 4 (`poly::log_tab::g128`): the entry {invc, log c} of a lane is one 16-byte
    /// load at a scalar offset, no gather instruction (AVX2 and scalar; on the 20 machines of the CI of 2026-12-18 a
    /// gather of the same table was 9% (Zen 3) and 28% (Zen 4 and 5) slower than the loads, and 3% faster on the three
    /// Intel machines). AVX-512 does not come here: `log_gm_impl` is shorter and more accurate.
    ///
    /// The correction moves z by c 2^-k, and r by c 2^-k invc. It is added late (see below), so the polynomial does not
    /// wait for it. The factor 2^-k is built from the bits of tmp (the top twelve are k) as -2 2^-k, the bits
    /// 0xC000... - (k << 52): a number for every k up to 1024 (the bits 0x8000..., -0, there) and not an infinity as
    /// -2^-k itself would be (0xBFF0... - (k << 52) is -inf at 1024, and c times it a NaN for an x above 1.49e308). The
    /// factor 2 is taken off the other factor, (r - 1) / 2.
    template<LogBase L, bool Corr, ArithBackend B>
    VX_INLINE typename B::val log_tab_impl(B b, typename B::val x, typename B::val shift, typename B::val c) {
        using S = poly::log_tab::g128;
        using C = log_constants<S, L>;
        const auto ix   = b.to_bits(x);
        const auto tmp  = b.isub(ix, kbits<S::off>(b));
        const auto m    = b.iand(tmp, kbits<0xfff0000000000000ULL>(b));              // k << 52
        const auto kd   = b.sub(b.top12_to_double(tmp), shift);                  // k, the exponent of x
        const auto z    = b.from_bits(b.isub(ix, m));                            // x 2^-k, in [off, 2 off)
        typename B::val invc, logc;
        // twice the cell (the cell is the bits below k, cut to the table): the index of the pair in the table
        const auto i2 = b.iand(b.ishr(tmp, S::cell_shift - 1), kbits<2 * ((std::uint64_t{1} << S::logn) - 1)>(b));
        b.lookup_pair_bits(log_pairs<C>::tab.data(), i2, invc, logc);
        const auto r    = b.fma(z, invc, b.k(-1.0));
        const auto r2   = b.mul(r, r);
        const auto r4   = b.mul(r2, r2);
        const auto r8   = b.mul(r4, r4);
        const auto q    = estrin<B>(b, r, r2, r4, r8, C::c);
        typename B::val hi;
        if constexpr (C::k_hi == 1.0) hi = b.add(kd, logc);
        else hi = b.fma(kd, b.k(C::k_hi), logc);
        auto rc = r;
        if constexpr (Corr) {
            // log(x + c) = log(x) + c / x to first order (c / x is under 2^-53, so the second order is under 2^-106),
            // and c / x = c 2^-k / z = c 2^-k invc / (1 + r) = t (1 - r + r^2 ...) with t = c 2^-k invc. Only t (1 - r)
            // is needed: the r^2 left over is 0.003 of a quantity that is below 2^-53 of x, which is below 0.06 ULP of
            // the result. It is added to r after the polynomial has started (the polynomial of r alone is what the
            // chain waits for; c comes from the sums and the square root before it, and is later than r in the
            // hyperbolic functions), in one fma: rc = r + t (1 - r) = r - (-2 t) ((r - 1) / 2) with -2 t = c (-2 2^-k
            // invc), the sign in the bits of the scale. (r - 1) / 2 is rounded: 1e-16 of a factor that needs 1e-3. The
            // bits of -2 2^-k are 0xC000... - (k << 52), the exponent field 1024 - k: -0 for k = 1024 (c is of no
            // weight there), and k stays in [-53, 1024] for every lane that is not repaired.
            const auto nsci = b.mul(b.from_bits(b.isub(kbits<0xC000000000000000ULL>(b), m)), invc);
            const auto rmh  = b.fma(r, b.k(0.5), b.k(-0.5));
            rc = b.fma(b.mul(c, nsci), rmh, r);
        }
        typename B::val u;
        if constexpr (C::s_hi == 1.0) u = b.add(hi, rc);
        else u = b.fma(rc, b.k(C::s_hi), hi);
        return b.fma(r2, q, u);
    }
    template<LogBase L, ArithBackend B>
    VX_INLINE typename B::val log_tab(B b, typename B::val x, typename B::val shift) {
        return log_tab_impl<L, false, B>(b, x, shift, shift);
    }

    /// log(x + c) in the base `L` by `vgetmantpd` and `vgetexppd`, for AVX-512 (the backends with `B::zmm`), for any
    /// double x: no branch, no special arm and no scaling of subnormals, because the two instructions take every
    /// class of operand. For a positive x, m is its mantissa in [0.75, 1.5) and -e the exponent that goes with it
    /// (x = m 2^e: `vgetexppd` of m less that of x); for a negative x (-inf too) m is NaN (`_MM_MANT_SIGN_nan`), for +-0
    /// it is +-1 and for +inf it is 1, with e = -inf or +inf (the cell is 0 and r finite whatever m is), and a NaN stays
    /// one (so log(+-0) = -inf, log(-x) = NaN, log(inf) = inf, log(NaN) = NaN come out of the arithmetic, and a
    /// subnormal is normalised by `vgetexppd`).
    ///
    /// The cell of m is the low four bits of the top of its bits, which `poly::log_gm` lays out so that the cells 0 and
    /// 15 hold m = 1 with invc = 1 (so r = m - 1 is exact next to 1); the two tables of 16 are read by `vpermi2pd`
    /// (it reads four bits of the index, so the index needs no mask). log_b x = e K + log c + r (s + r Q(r)) with
    /// r = m invc - 1, Q of degree 8 by Horner (8 fma, 11 in all), s = 1 / ln b and K = log_b 2 (the coefficients of Q
    /// are already scaled by s). Taken from the AVX-512 research of this repository, which follows the logarithm
    /// of Intel's SVML. 19 vector instructions against 23 of `log_tab` with 16 cells.
    ///
    /// With `Corr` the argument is x + c, c the part of it that rounding left out of x (no larger than half an ULP of
    /// x; `log1p_core` and the hyperbolic functions): log(x + c) = log(x) + c / x to first order (c / x is under
    /// 2^-53, so the second order is under 2^-106), and c / x = c 2^-e / (m (1 + r) / ... ) = t (1 - r + r^2 ...) with
    /// t = c 2^-e invc (`vscalefpd`: one instruction, and finite for every e of a normal x). Only t (1 - r) is needed
    /// (the r^2 left over is under 3% of a quantity below 2^-53 of x), added to the sum that holds the result, scaled
    /// by s, in one fma at the end: the correction does not delay the polynomial.
    template<LogBase L, bool Corr, ArithBackend B>
    VX_INLINE typename B::val log_gm_impl(B b, typename B::val x, typename B::val c) {
        using G = std::conditional_t<L == LogBase::Ln, poly::log_gm::Ln,
                  std::conditional_t<L == LogBase::Log2, poly::log_gm::Log2,
                  std::conditional_t<L == LogBase::Log10, poly::log_gm::Log10, poly::log_gm::Half>>>;
        const auto m    = b.getmant75(x);
        const auto en   = b.sub(b.getexp(m), b.getexp(x));   // -e
        const auto idx  = b.ishr(b.to_bits(m), 48);
        const auto invc = b.from_bits(b.lookup16_bits(poly::log_gm::invc, idx));
        const auto logc = b.from_bits(b.lookup16_bits(G::logc, idx));
        const auto r    = b.fma(m, invc, b.k(-1.0));
        auto q = b.k(G::q[8]);
        for (int i = 7; i >= 0; --i) q = b.fma(q, r, b.k(G::q[i]));
        typename B::val hi;
        if constexpr (G::k == 1.0) hi = b.sub(logc, en);
        else hi = b.fma(en, b.k(-G::k), logc);
        const auto p = b.fma(r, q, b.k(G::s));   // s (1 + r Q(r))
        const auto out = b.fma(r, p, hi);
        if constexpr (Corr) {
            const auto t = b.mul(b.scale2(c, en), invc);                  // c 2^-e invc
            return b.fma(b.mul(t, b.sub(b.k(1.0), r)), b.k(G::s), out);   // s t (1 - r)
        } else {
            static_cast<void>(c);
            return out;
        }
    }
    template<LogBase L, ArithBackend B>
    VX_INLINE typename B::val log_gm(B b, typename B::val x) {
        static_assert(L != LogBase::Half);
        return log_gm_impl<L, false, B>(b, x, x);
    }

    /// log(x + c) in the base `L`, `Corr` form of the logarithm of this backend (`log_gm_impl` or `log_tab_impl`).
    template<LogBase L, ArithBackend B>
    VX_INLINE typename B::val log_corr(B b, typename B::val x, typename B::val c) {
        if constexpr (B::zmm) return log_gm_impl<L, true, B>(b, x, c);
        else return log_tab_impl<L, true, B>(b, x, b.k(0.0), c);
    }

    /// The second evaluation of `log_family`, for the lanes that are not ordinary numbers: a subnormal x is scaled by
    /// 2^54 and 54 is taken off the exponent, and `log_specials` applies the C results. Behind a call that is not
    /// inlined: the caller keeps the short path only, and the optimizer cannot split the function in a way that
    /// leaves half of this arm in the loop that calls it (the same shape as `pow_wide_call`).
    template<LogBase L, ArithBackend B>
    [[gnu::noinline, gnu::cold]] typename B::val log_family_special(B b, typename B::val x) {
        const auto tiny = b.abs(x);
        const auto up   = b.select_lt(tiny, b.k(std::numeric_limits<double>::min()), b.k(0x1p54), b.k(1.0));
        const auto sh   = b.select_lt(tiny, b.k(std::numeric_limits<double>::min()), b.k(54.0), b.k(0.0));
        return log_specials<B>(b, x, log_tab<L, B>(b, b.mul(x, up), sh));
    }

    /// The logarithm in the base `L` of any double, with the special values of C: log(+-0) = -inf, log(x < 0) = NaN,
    /// log(+inf) = +inf, NaN kept, and the subnormals included.
    ///
    /// On AVX-512 that is `log_gm`. Elsewhere the special values and the subnormals take a second evaluation
    /// (`log_family_special`) that runs only when some lane needs it, behind one test that every lane is an ordinary
    /// number. The lanes that need nothing get the same bits from it, so a result never depends on the neighbours.
    template<LogBase L, ArithBackend B>
    VX_INLINE typename B::val log_family(B b, typename B::val x) {
        if constexpr (B::zmm) {
            return log_gm<L, B>(b, x);
        } else {
            auto out = log_tab<L, B>(b, x, b.k(0.0));
            // One test tells whether every lane is an ordinary number, in [DBL_MIN, DBL_MAX] (zeros, subnormals,
            // negative numbers, infinities and NaNs take the second evaluation).
            if (!b.all_normal_positive(x)) [[unlikely]] out = log_family_special<L, B>(b, x);
            return out;
        }
    }

    /// ln x for every double, the special values of C and the subnormals included (`log_family`). Measured max error
    /// 2.2 ULP with AVX2 and scalar (dense search, 2 000 000 points an interval: 2.18 on [1.417, 2], 1.89 on [0.5,
    /// 0.708], 1.8 or less elsewhere) and 1.55 with AVX-512 (`log_gm_impl`), against 1.5 (AVX2) and 2.7 (AVX-512) for
    /// Intel SVML's default tier and 1.6 for glibc's libmvec. log2 has 2.06 and 1.91 (AVX-512), log10 1.73 and 2.13.
    template<ArithBackend B>
    VX_INLINE typename B::val log_core(B b, typename B::val x) {
        return log_family<LogBase::Ln, B>(b, x);
    }
    /// log2 x, the same kernel with the series scaled by 1/ln 2 (so there is no multiplication by it afterwards).
    template<ArithBackend B>
    VX_INLINE typename B::val log2_core(B b, typename B::val x) {
        return log_family<LogBase::Log2, B>(b, x);
    }
    /// log10 x, the same kernel with the series scaled by 1/ln 10.
    template<ArithBackend B>
    VX_INLINE typename B::val log10_core(B b, typename B::val x) {
        return log_family<LogBase::Log10, B>(b, x);
    }

    /// e^-z for 0 <= z <= 1.6 to within 2e-4 (the Taylor polynomial of degree 8). Only for the first-order corrections
    /// of `normal_inv_newton_core`, where it multiplies a term below 2^-53 of the result.
    template<ArithBackend B>
    VX_INLINE typename B::val exp_neg_taylor(B b, typename B::val z) {
        namespace E = poly::exp_;
        const auto w = b.neg(z);
        auto r = b.k(E::C8);
        r = b.fma(r, w, b.k(E::C7)); r = b.fma(r, w, b.k(E::C6)); r = b.fma(r, w, b.k(E::C5));
        r = b.fma(r, w, b.k(E::C4)); r = b.fma(r, w, b.k(E::C3)); r = b.fma(r, w, b.k(E::C2));
        r = b.fma(r, w, b.k(1.0));
        return b.fma(r, w, b.k(1.0));
    }

    /// The three table kernels below (erf, erfc, normal_cdf) share one scheme, generated into poly::gauss_tab (see
    /// tools/ref/gen_gauss_tables.py; a Taylor-around-a-grid design in the family of the erf/erfc of Intel's SVML and
    /// of SLEEF's tables, with a Hermite form of the series that is vxcore's): the function f and its derivative on the
    /// grid r = k / G, and f(r + d) = f(r) + f'(r) S(d) with S(d) = d (e_0 + e_1 d + ... + e_n d^n), r the grid point
    /// nearest the argument, |d| <= 1/(2G). S is the integral of a Gaussian e^(-2 r t - t^2) (e^(-r t - t^2 / 2) for
    /// the normal distribution), so e_n is a Hermite polynomial in r of the parity of n. In the grid number kd it is a
    /// Horner form in s = kd^2 (exact), times kd when n is odd: a handful of fmas, and no division, no exponential.
    ///
    /// The grid step for the argument `a`: kd = round(a G) (through the 2^52 shift: an fma with an exact constant
    /// gives the sum a G + 1.5 2^52 in one rounding, and kd is the sum less the shift), d = a - kd / G (G a power of
    /// two: an fma with an exact constant, so exact), and the bits of the sum, whose low dword is kd as an integer
    /// (the mantissa field of 1.5 2^52 + kd is 2^51 + kd): the row number of `lookup_rows` once the table offset is
    /// added, which limits it to the table, so there is no conversion of kd to an integer and no `min`. `a` is limited
    /// to the grid by the caller (a NaN stays one: its result is a NaN, and its row is some number that `lookup_rows`
    /// limits).
    template<ArithBackend B>
    VX_INLINE void gauss_grid(B b, typename B::val a, double g, typename B::val& kd, typename B::val& d,
                              typename B::bits& row) {
        const auto shift = b.k(0x1.8p52);
        const auto sum   = b.fma(a, b.k(g), shift);
        kd  = b.sub(sum, shift);
        d   = b.fma(kd, b.k(-1.0 / g), a);
        row = b.to_bits(sum);
    }

    /// e_n / kd^(n mod 2) of the series `Ser` (a struct of poly::gauss_tab): the Horner form in s = kd^2.
    template<ArithBackend B, class Ser>
    VX_INLINE typename B::val gauss_coeff(B b, typename B::val s, int n) {
        return horner<B>(b, s, Ser::c + Ser::off[n], static_cast<std::size_t>(Ser::off[n + 1] - Ser::off[n]));
    }

    /// 1 + e_1 d + ... + e_n d^n for n = Ser::degree, the Hermite coefficients e_k of grid number kd (s = kd^2) and d
    /// the offset from the grid point. Even and odd powers are summed apart, in w = d^2:
    ///   even  1 + e_2 w + e_4 w^2 + ...          odd  kd d (e_1/kd + e_3/kd w + e_5/kd w^2 + ...)
    /// two short chains whose coefficients are polynomials in s, and one fma to join them.
    template<ArithBackend B, class Ser>
    VX_INLINE typename B::val gauss_series(B b, typename B::val kd, typename B::val s, typename B::val d) {
        constexpr int deg = Ser::degree;
        constexpr int top_even = deg - deg % 2;
        constexpr int top_odd  = deg - 1 + deg % 2;
        const auto w = b.mul(d, d);
        auto ev = gauss_coeff<B, Ser>(b, s, top_even);
        for (int n = top_even - 2; n >= 2; n -= 2) ev = b.fma(ev, w, gauss_coeff<B, Ser>(b, s, n));
        ev = b.fma(ev, w, b.k(1.0));
        auto od = gauss_coeff<B, Ser>(b, s, top_odd);
        for (int n = top_odd - 2; n >= 1; n -= 2) od = b.fma(od, w, gauss_coeff<B, Ser>(b, s, n));
        return b.fma(b.mul(kd, d), od, ev);
    }

    /// R(w) / S(w) of fdlibm's erfc tail for the argument `a`, w = 1/a^2: the (ra, sa) rationals below a = 1/0.35 and
    /// the (rb, sb) ones above, selected by lane through their coefficients (the shorter one padded with leading
    /// zeros), so that each of R and S is one chain of fmas. |R/S| < 0.011.
    template<ArithBackend B>
    VX_INLINE typename B::val erfc_tail_ratio(B b, typename B::val a, typename B::val w) {
        namespace E = poly::erf_fdlibm_;
        const auto split = b.k(E::tail_split);
        auto r = b.select_lt(a, split, b.k(E::ra[0]), b.k(0.0));
        for (std::size_t i = 1; i < 8; ++i)
            r = b.fma(r, w, b.select_lt(a, split, b.k(E::ra[i]), b.k(E::rb[i - 1])));
        auto s = b.select_lt(a, split, b.k(E::sa[0]), b.k(0.0));
        for (std::size_t i = 1; i < 8; ++i)
            s = b.fma(s, w, b.select_lt(a, split, b.k(E::sa[i]), b.k(E::sb[i - 1])));
        s = b.fma(s, w, b.k(1.0));
        return b.div(r, s);
    }

    /// e^(-sq - 0.5625 + t) = (h + l) 2^n for `sq` + `sq_lo` >= 0.5625 given as a pair and |t| < 0.011. The three terms
    /// of the exponent are added with TwoSum, and every rounding error goes into the low part that `exp_pair` takes.
    template<ArithBackend B>
    VX_INLINE void erfc_tail_exp(B b, typename B::val sq, typename B::val sq_lo, typename B::val t, typename B::val& h,
                       typename B::val& l, typename B::val& n) {
        const auto u  = b.add(sq, b.k(0.5625));
        const auto e1 = b.sub(b.k(0.5625), b.sub(u, sq));     // exact (sq >= 0.5625): sq + 0.5625 = u + e1
        typename B::val s, e;
        two_sum<B>(b, b.neg(u), t, s, e);
        exp_pair<B>(b, s, b.sub(e, b.add(e1, sq_lo)), h, l, n);
    }

    /// erfc(a) for 1.25 <= a <= 27.5 (the caller clamps): fdlibm's tail e^(-a^2 - 0.5625 + R/S) / a, with the square
    /// taken exactly, the exponent summed by `erfc_tail_exp` and 1/a as a pair. Measured: 1.4 ULP at the worst, just
    /// above 1.25, and under 0.8 from 2.86 on.
    template<ArithBackend B>
    VX_INLINE typename B::val erfc_tail(B b, typename B::val a) {
        const auto one   = b.k(1.0);
        const auto sq    = b.mul(a, a);
        const auto sq_lo = b.fma(a, a, b.neg(sq));
        const auto inv   = b.div(one, a);
        const auto rem   = b.fma(b.neg(inv), a, one);         // exact: 1 - inv a
        const auto t     = erfc_tail_ratio<B>(b, a, b.mul(inv, inv));
        typename B::val h, l, n;
        erfc_tail_exp<B>(b, sq, sq_lo, t, h, l, n);
        // (h + l) / a = (h + l) (inv + inv rem)
        const auto q  = b.mul(h, inv);
        const auto ql = b.fma(h, b.mul(inv, rem), b.fma(l, inv, b.fma(h, inv, b.neg(q))));
        return scale_pow2<B>(b, b.add(q, ql), n);
    }

    /// erf(x), max error 1.8 ULP (1.0 outside [-0.25, 0.25]; dense search, tests/vx/test_math.cpp): a table of erf and
    /// its derivative on the grid k / 256 up to 6 (1537 doubles in pairs, 24.6 KB) and the series of degree 4
    /// (`gauss_grid`), on |x|, with the sign copied back. No gather instruction: the pair of table entries of a lane is
    /// one 16-byte load (`lookup_rows`). |x| is clamped to 6, where erf is 1 to within half an ULP, so the result is
    /// exactly +-1 from there on, infinities included. Exactly odd: erf(+-0) = +-0, NaN gives NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val erf_core(B b, typename B::val x) {
        namespace T = poly::gauss_tab;
        const auto a  = b.min(b.k(T::erf_r_max), b.abs(x));    // a NaN stays one: vminpd gives its second operand
        typename B::val kd, d;
        typename B::bits row;
        gauss_grid<B>(b, a, T::erf_g, kd, d, row);
        const auto tv = b.template lookup_rows<2, static_cast<unsigned>(T::erf_k_max) + 1, 1>(T::erf_tab, row);
        const auto hi = tv[0], sc = tv[1];
        const auto s   = b.mul(kd, kd);
        const auto acc = gauss_series<B, T::erf_series>(b, kd, s, d);
        return b.copysign(b.fma(b.mul(sc, d), acc, hi), x);
    }

    /// `-v` by the sign bit, an integer add of 2^63: one cycle, where `neg` is the floating-point `0 - v` of four. Zero
    /// and NaN change sign too.
    template<ArithBackend B>
    VX_INLINE typename B::val flip_sign(B b, typename B::val v) {
        return b.from_bits(b.iadd(b.to_bits(v), kbits<1ULL << 63>(b)));
    }

    /// log(x) = hi + lo for a positive normal x, given by its bits `ix`, hi the double nearest to the sum k ln2 + log c + r -
    /// r^2/2 + r^3 Q(r) and lo the rest (|lo| <= ulp(hi)/2), as an accurate pair: the relative error is about 2^-65, which a
    /// result up to |y log x| = 745 needs for any y (it adds under 0.05 ULP there: the maxima of
    /// `Math.PowAccuracyInEveryRegion`). For `pow_wide`, the lanes that the fast pair of `pow_log` does not cover.
    /// `shift` is subtracted from the binary exponent, for a subnormal x scaled by 2^54 (`pow_wide`). For another x the
    /// value is finite garbage, to be replaced by the caller.
    ///
    /// The logarithm of ARM's optimized-routines pow (math/scalar/ha/pow.c, MIT OR Apache-2.0 WITH LLVM-exception),
    /// reimplemented with 64 buckets (poly::pow_wide_tab, tools/ref/gen_pow_tables.py): x = 2^k z with z in [0.708, 1.417)
    /// in one of 64 buckets given by the bits of x (the integer difference of the bits of x and of OFF has k in its top
    /// twelve bits and the bucket in the next six), c near the middle of the bucket with 1/c a short binary fraction, so
    /// that r = z / c - 1 is one fma and exact (|r| <= 2^-6.5), and log x = k ln2 + log c + r - r^2/2 + r^3 Q(r). The
    /// terms down to r^2/2 are summed as a pair by Fast2Sum (the bucket of 1 has c = 1, so that x next to 1 has no
    /// cancellation: z - 1 is exact and the relative error stays that of the series); Q is a polynomial of degree 6.
    /// The table entry of a lane is one 16-byte row, read by `lookup_pair_bits` (a load at a scalar offset, no gather
    /// instruction).
    template<ArithBackend B>
    VX_INLINE void pow_log_wide(B b, typename B::bits ix, typename B::val shift, typename B::val& hi, typename B::val& lo) {
        namespace T = poly::pow_wide_tab;
        // The top twelve bits of tmp are k + 1075 (never negative), its low 52 bits are those of bits(x) - OFF.
        const auto tmp = b.isub(ix, kbits<T::log_off - (1075ULL << 52)>(b));
        const auto row = b.iand(b.ishr(tmp, T::log_bucket_shift - 1), kbits<2 * 63>(b));             // 2 * bucket
        // k + 1075 turned into a double through 2^52 and corrected: k - shift.
        const auto kd  = b.sub(b.from_bits(b.iadd(b.ishr(tmp, 52), kbits<0x4330000000000000ULL>(b))), b.add(b.k(0x1p52 + 1075.0), shift));
        const auto z   = b.from_bits(b.iadd(b.iand(tmp, kbits<0x000fffffffffffffULL>(b)), kbits<T::log_off>(b)));
        // The entry is {logc, w}: w is logctail with invc in its low 18 bits (poly::pow_wide_tab::log_tab). Those bits stay
        // in logctail as noise of at most 2^-34 of it, 2^-78 in all.
        typename B::val logc, logctail;
        b.lookup_pair_bits(T::log_tab, row, logc, logctail);
        const auto invc = b.from_bits(b.ishl(b.iand(b.to_bits(logctail), kbits<0x3ffff>(b)), 45));

        const auto r   = b.fma(z, invc, b.k(-1.0));                                // exact
        const auto ar  = b.mul(b.k(-0.5), r);
        // k ln2 + log c + r as a pair: k ln2_hi + logc is exact, and it is 0 or at least |r| (the table is checked).
        const auto t1  = b.fma(kd, b.k(T::ln2_hi), logc);
        const auto t2  = b.add(t1, r);
        const auto lo1 = b.fma(kd, b.k(T::ln2_lo), logctail);
        const auto lo2 = b.add(b.sub(t1, t2), r);
        // - r^2/2 as a pair, added to t2 by Fast2Sum (|t2| >= r^2/2).
        const auto ar2 = b.mul(r, ar);
        const auto ar3 = b.mul(r, ar2);
        const auto h   = b.add(t2, ar2);
        const auto lo4 = b.add(b.sub(t2, h), ar2);
        // r^3 Q(r) = ar3 T(r, ar2), T = A0 + ar2 A1 + ar2^2 A2 + ar2^3 A3, A_k = a[k][0] + a[k][1] r (A3 constant).
        const auto A0 = b.fma(b.k(T::log_a[0][1]), r, b.k(T::log_a[0][0]));
        const auto A1 = b.fma(b.k(T::log_a[1][1]), r, b.k(T::log_a[1][0]));
        const auto A2 = b.fma(b.k(T::log_a[2][1]), r, b.k(T::log_a[2][0]));
        const auto q01 = b.fma(ar2, A1, A0);                                    // Estrin: the chain is 3 fma long
        const auto q23 = b.fma(ar2, b.k(T::log_a[3][0]), A2);
        const auto tt  = b.fma(b.mul(ar2, ar2), q23, q01);
        const auto p   = b.mul(ar3, tt);
        const auto lo3 = b.fma(ar, r, flip_sign<B>(b, ar2));                    // the error of ar2
        const auto l   = b.add(b.add(lo4, p), b.add(lo2, b.add(lo1, lo3)));
        // hi + lo renormalised (|lo| <= ulp(hi)/2) by Fast2Sum, as ARM's: without it lo holds r^3/3, up to 2^-21
        // whatever hi is, and y lo is not small for a large y.
        const auto y = b.add(h, l);
        hi = y;
        lo = b.add(b.sub(h, y), l);
    }

    /// e^(eh + el) over the whole range of the result (the lanes that `pow_exp` leaves out), ARM's exp_inline with its
    /// `specialcase` (optimized-routines math/scalar/ha/pow.c, same license): eh = n ln2/64 + r with |r| <= ln2/128,
    /// e^(eh + el) = 2^(n/64) e^(r + el) and the table's 2^(j/64) = H (1 + tail), so the result is scale + scale (tail + r +
    /// r^2 P(r)), one fma at the end. Where 704.5 <= |eh| the scale 2^(n/64) no longer fits the exponent field: it is taken in
    /// two parts, y2 * 2^1009 for eh > 0 and y2 * 2^-1022 below, where a y2 under 1 is first rounded to the grid of 2^-52 so
    /// that the scaling into the subnormal range does not round twice. The result overflows to +inf above 709.79 and is +0
    /// below -745.14; a NaN gives NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_exp_wide(B b, typename B::val eh, typename B::val el) {
        namespace T = poly::pow_wide_tab;
        const auto shift = b.k(T::exp_shift);
        const auto z     = b.fma(eh, b.k(T::exp_inv_ln2_n), shift);   // eh N / ln2 + 1.5 2^52: n in the low bits
        const auto u     = b.to_bits(z);
        const auto kd    = b.sub(z, shift);                            // n, exact
        auto r = b.fma(kd, b.k(T::exp_neg_ln2_hi_n), eh);               // exact
        r      = b.fma(kd, b.k(T::exp_neg_ln2_lo_n), r);
        r      = b.add(r, el);
        // The entry j = n mod 64 is the pair {tail, sbits} at 2 j; adding n << 46 to sbits puts the exponent in.
        typename B::val tail, sb;
        b.lookup_pair_bits(reinterpret_cast<const double*>(T::exp_tab), b.iand(b.ishl(u, 1), kbits<2 * 63>(b)), tail, sb);
        const auto sbits = b.iadd(b.to_bits(sb), b.ishl(u, T::exp_n_shift));
        const auto r2    = b.mul(r, r);
        const auto p01   = b.fma(b.k(T::exp_p[1]), r, b.k(T::exp_p[0]));
        const auto p23   = b.fma(b.k(T::exp_p[3]), r, b.k(T::exp_p[2]));
        const auto s0    = b.add(tail, r);
        const auto s1    = b.fma(r2, p01, s0);
        const auto tmp   = b.fma(b.mul(r2, r2), p23, s1);             // tail + r + r^2 P(r)
        auto out = b.fma(b.from_bits(sbits), tmp, b.from_bits(sbits));
        const auto bias = b.select_bits_lt(b.k(0.0), eh, kbits<static_cast<std::uint64_t>(-1009) << 52>(b), kbits<1022ULL << 52>(b));
        const auto s2   = b.from_bits(b.iadd(sbits, bias));       // 2^(n/64) / 2^1009 (eh > 0) or 2^1022 times it
        const auto y2   = b.fma(s2, tmp, s2);
        // Where y2 < 1 (the results that are subnormal): 1 + y2 is rounded once to the grid of 2^-52, with the
        // error of y2 (lo1) and of that sum kept, and y3 is y2 on that grid.
        const auto hi1  = b.add(b.k(1.0), y2);
        const auto lo1  = b.fma(s2, tmp, b.sub(s2, y2));
        const auto lo2  = b.add(b.add(b.sub(b.k(1.0), hi1), y2), lo1);
        const auto y3   = b.sub(b.add(hi1, lo2), b.k(1.0));
        const auto y4   = b.select_lt(y2, b.k(1.0), y3, y2);
        const auto mult = b.select_lt(b.k(0.0), eh, b.k(0x1p1009), b.k(0x1p-1022));
        out = b.select_lt(b.k(704.5), b.abs(eh), b.mul(y4, mult), out);
        out = b.select_lt(b.k(709.79), eh, b.k(std::numeric_limits<double>::infinity()), out);
        out = b.select_lt(eh, b.k(-745.14), b.k(0.0), out);
        return out;
    }

    /// log(x) = hi + lo + r^3 Q for a positive normal x, given by its bits `ix`, in the parts that `pow_core` needs: hi =
    /// k ln2 + log c + r - r^2/2 rounded, lo what that rounding and the table's tails leave, and the rest r^3 Q(r) as the
    /// two factors `r3` = r^3 and `poly` = Q(r) (about 1/3), so that its product with y is one fma (`pow_el`). For
    /// |y| < 128 (the domain of `pow_core`) the absolute error of the sum is below 2^-61.5 (the polynomial, 2^-61.7; the
    /// roundings of lo and of the fma that adds it are 2^-62), so that y log x is right to 2^-54.5 whatever x is: the
    /// error in ULP of the result is |y| 2^53 times that, 0.35 at most. |lo + r^3 Q| < 2^-13.5 (r^3/3, |r| <= 2^-4).
    /// `shift` is subtracted from the binary exponent, for a subnormal x scaled by 2^54 (`pow_wide`). For another x the
    /// value is finite garbage, to be replaced by the caller.
    ///
    /// The logarithm of ARM's optimized-routines pow (math/scalar/ha/pow.c, MIT OR Apache-2.0 WITH LLVM-exception) with
    /// eight buckets instead of 128 (poly::pow_tab, tools/ref/gen_pow_tables.py): x = 2^k z with z in [0.7, 1.4) in one
    /// of eight buckets given by the bits of x (the integer difference of the bits of x and of OFF has k in its top twelve
    /// bits and the bucket in the next three), c near the middle of the bucket with 1/c a short binary fraction, so that
    /// r = z / c - 1 is one fma and exact (|r| <= 2^-4), and log x = k ln2 + log c + r - r^2/2 + r^3 Q(r), Q a polynomial
    /// of degree 8. k ln2 + log c + r and then - r^2/2 are added as pairs by Fast2Sum (|r^2/2| <= 2^-9 <= |k ln2 + log c +
    /// r| except where the sum is 0). The error of r^2 (2^-62) and the error of r^3 are dropped. The three columns of the
    /// table (invc, logc, logctail) are registers of eight on AVX-512 and two on AVX2 (`lookup8_bits`, a permute, where
    /// 64 entries are a store, scalar loads and a chain of shuffles: 20 cycles of latency on a Cascade Lake Xeon, whose
    /// speed here is that of the dependent chain, not of the number of operations: about 75 cycles per vector).
    template<ArithBackend B>
    VX_INLINE void pow_log(B b, typename B::bits ix, typename B::val shift, typename B::val& hi, typename B::val& lo,
                           typename B::val& lo4, typename B::val& r3, typename B::val& poly) {
        namespace T = poly::pow_tab;
        // The top twelve bits of tmp are k + 1075 (never negative), its low 52 bits are those of bits(x) - OFF.
        const auto tmp = b.isub(ix, kbits<T::log_off - (1075ULL << 52)>(b));
        // k + 1075 turned into a double through 2^52 and corrected: k - shift.
        const auto kd  = b.sub(b.from_bits(b.iadd(b.ishr(tmp, 52), kbits<0x4330000000000000ULL>(b))), b.add(b.k(0x1p52 + 1075.0), shift));
        const auto z   = b.from_bits(b.iadd(b.iand(tmp, kbits<0x000fffffffffffffULL>(b)), kbits<T::log_off>(b)));
        // The bucket is bits 49 to 51 of tmp (`lookup8_bits` reads the low three bits of its index).
        const auto bucket = b.ishr(tmp, T::log_bucket_shift);
        const auto invc   = b.from_bits(b.lookup8_bits(T::log_invc_bits, bucket));
        const auto logc   = b.from_bits(b.lookup8_bits(T::log_c_bits, bucket));
        const auto tail   = b.from_bits(b.lookup8_bits(T::log_tail_bits, bucket));

        const auto r   = b.fma(z, invc, b.k(-1.0));                                // exact
        // k ln2 + log c + r as a pair: k ln2_hi + logc is exact, and it is 0 or at least |r| (the table is checked).
        const auto t1  = b.fma(kd, b.k(T::ln2_hi), logc);
        const auto t2  = b.add(t1, r);
        const auto lo2 = b.add(b.sub(t1, t2), r);
        const auto lo1 = b.fma(kd, b.k(T::ln2_lo), tail);
        // - r^2/2 added to t2, with the error of that sum.
        const auto r2  = b.mul(r, r);
        const auto h   = b.fma(r2, b.k(-0.5), t2);
        lo4 = b.fma(r2, b.k(-0.5), b.sub(t2, h));
        hi  = h;
        lo  = b.add(lo2, lo1);
        // r^3 Q(r), Q by Estrin: pairs of coefficients, then r^2, r^4 and r^8 (the chain is four fma long).
        r3 = b.mul(r, r2);
        const auto r4 = b.mul(r2, r2);
        const auto r8 = b.mul(r4, r4);
        const auto c01 = b.fma(b.k(T::log_q[1]), r, b.k(T::log_q[0]));
        const auto c23 = b.fma(b.k(T::log_q[3]), r, b.k(T::log_q[2]));
        const auto c45 = b.fma(b.k(T::log_q[5]), r, b.k(T::log_q[4]));
        const auto c67 = b.fma(b.k(T::log_q[7]), r, b.k(T::log_q[6]));
        poly = b.fma(r8, b.k(T::log_q[8]), b.fma(r4, b.fma(r2, c67, c45), b.fma(r2, c23, c01)));
    }

    /// The low part of y log x as one number: the error of y hi (an fma), y (lo + lo4) and y r^3 Q, from the parts of
    /// `pow_log` and eh = y hi. |el| < 2^-6.5 for |y| < 128. The terms are added as a tree, the late ones (lo4, which
    /// follows hi, and the polynomial) last: the sum is ready two additions after hi, where a chain would take four.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_el(B b, typename B::val y, typename B::val hi, typename B::val eh, typename B::val lo,
                                     typename B::val lo4, typename B::val r3, typename B::val poly) {
        const auto e1 = b.fma(y, hi, flip_sign<B>(b, eh));
        const auto ea = b.fma(y, lo4, b.mul(y, lo));
        const auto eb = b.fma(b.mul(y, r3), poly, e1);
        return b.add(ea, eb);
    }

    /// e^(eh + el) for |eh| < 704.5 and |el| < 2^-6.5 (`pow_exp_wide` takes the rest): eh = n ln2/8 + r with |r| <= ln2/16,
    /// e^(eh + el) = 2^(n/8) e^(r + el) and the table's 2^(j/8) = H, so the result is scale + scale (r + r^2 P(r)), one fma
    /// at the end, with a polynomial of degree 5 for P (ARM's exp_inline has 128 entries and degree 3 (optimized-routines
    /// math/scalar/ha/pow.c, same license)). The 2^(j/8) are taken as the double nearest, the tail of ARM's table is
    /// dropped: that is 0.5 ULP, for a table of one column, a register on AVX-512 and two on AVX2 (`lookup8_bits`).
    /// The error is that of the rounding of H, the final rounding and 0.14 x 2^-53 of the polynomial.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_exp(B b, typename B::val eh, typename B::val el) {
        namespace T = poly::pow_tab;
        const auto shift = b.k(T::exp_shift);
        const auto z     = b.fma(eh, b.k(T::exp_inv_ln2_n), shift);   // eh N / ln2 + 1.5 2^52: n in the low bits
        const auto u     = b.to_bits(z);
        const auto kd    = b.sub(z, shift);                            // n, exact
        auto r = b.fma(kd, b.k(T::exp_neg_ln2_hi_n), eh);               // exact
        r      = b.fma(kd, b.k(T::exp_neg_ln2_lo_n), r);
        r      = b.add(r, el);
        // The entry j = n mod 8 is the sbits of 2^(j/8) (the low three bits of u); adding n << 49 puts the exponent in.
        const auto sbits = b.iadd(b.lookup8_bits(T::exp_sb, u), b.ishl(u, T::exp_n_shift));
        const auto scale = b.from_bits(sbits);                         // 2^(n/8) while |eh| < 704.5
        const auto r2    = b.mul(r, r);
        const auto r4    = b.mul(r2, r2);
        const auto p01   = b.fma(b.k(T::exp_p[1]), r, b.k(T::exp_p[0]));
        const auto p23   = b.fma(b.k(T::exp_p[3]), r, b.k(T::exp_p[2]));
        const auto p45   = b.fma(b.k(T::exp_p[5]), r, b.k(T::exp_p[4]));
        const auto tmp   = b.fma(r2, b.fma(r4, p45, b.fma(r2, p23, p01)), r);   // r + r^2 P(r)
        return b.fma(scale, tmp, scale);
    }

    /// The special cases of C's `pow` applied to `r`, the value of e^(y log|x|) computed by the caller: pow(x, 0) = 1
    /// and pow(1, y) = 1 even for NaN; a negative x with an integer y gives the sign (-1)^y, with a non-integer y NaN;
    /// zeros and infinities as C23 F.10.4.5 says.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_specials(B b, typename B::val x, typename B::val y, typename B::val r) {
        const auto zero = b.k(0.0);
        const auto one  = b.k(1.0);
        const auto half = b.k(0.5);
        const auto inf  = b.k(std::numeric_limits<double>::infinity());
        const auto big  = b.k(std::numeric_limits<double>::max());
        const auto ax   = b.abs(x);
        const auto nan_x = flag_nan<B>(b, x);
        const auto nan_y = flag_nan<B>(b, y);
        // |x| infinite or zero.
        r = b.select_lt(big, ax, b.select_lt(y, zero, zero, inf), r);
        const auto ax_zero = b.sub(b.sub(one, flag_lt<B>(b, zero, ax)), nan_x);
        r = b.select_lt(half, ax_zero, b.select_lt(y, zero, inf, zero), r);
        // y infinite: 0, 1 or inf by |x| against 1.
        r = b.select_lt(big, y, b.select_lt(ax, one, zero, b.select_lt(one, ax, inf, one)), r);
        r = b.select_lt(y, b.neg(big), b.select_lt(ax, one, inf, b.select_lt(one, ax, zero, one)), r);
        // Sign: x with its sign bit set and y an odd integer. (An infinite y counts as even.)
        const auto y_frac  = b.sub(y, b.floor(y));
        const auto not_int = flag_lt<B>(b, zero, y_frac);
        const auto y_half  = b.mul(y, half);
        const auto odd     = b.mul(b.sub(one, not_int), flag_lt<B>(b, b.k(0.25), b.sub(y_half, b.floor(y_half))));
        const auto signbit = flag_lt<B>(b, b.copysign(one, x), zero);
        r = b.select_lt(half, b.mul(signbit, odd), b.copysign(r, b.k(-1.0)), r);
        // A finite negative x with a non-integer y has no real power. (-inf has: +inf or +0, from |x| above.)
        const auto finite_neg = b.mul(flag_lt<B>(b, x, zero), flag_lt<B>(b, b.neg(inf), x));
        r = b.select_lt(half, b.mul(finite_neg, not_int), b.k(std::numeric_limits<double>::quiet_NaN()), r);
        // NaN in, NaN out; then the two cases that are 1 whatever the other argument.
        r = b.select_lt(half, b.add(nan_x, nan_y), b.add(x, y), r);
        const auto y_zero = b.sub(b.sub(one, flag_lt<B>(b, zero, b.abs(y))), nan_y);
        const auto x_one  = b.sub(b.sub(one, flag_lt<B>(b, zero, b.abs(b.sub(x, one)))), nan_x);
        return b.select_lt(half, b.add(y_zero, x_one), one, r);
    }

    /// The reach of the pair (y, eh = y hi) in `pow_exp`: |eh| + |y| 704.5/128 is below 704.5 when |eh| < 704.5 and
    /// |y| < 128 (a little more than both), and then |el| < 2^-6.5 with the |lo + r^3 Q| < 2^-13.5 of `pow_log`, the range
    /// that the polynomial of `pow_exp` is fitted on. NaN (y or eh) and infinity give a result that is not below.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_reach(B b, typename B::val y, typename B::val eh) {
        return b.fma(b.abs(y), b.k(704.5 / 128.0), b.abs(eh));
    }

    /// x^y for any x and y: the result of `pow_core` for every lane, computed for the lanes that `pow_core` leaves to
    /// it (x = +-0, infinite, NaN, negative or subnormal; y infinite or NaN; |y| of 128 or more; |y log x| of 704.5 or
    /// more). A lane that `pow_core` can compute gets its bits (the same operations), whatever the other lanes are.
    /// For the others |x| is scaled by 2^54 if it is subnormal and the exponent corrected, log x is renormalised,
    /// `pow_exp<true>` covers the range up to overflow and underflow, and `pow_specials` applies the cases of C.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_wide(B b, typename B::val x, typename B::val y) {
        typename B::val xs, shift, lh, ll, l4, r3, pl, yr, tr;
        unsubnormal<B>(b, b.abs(x), xs, shift);
        const auto ixs = b.to_bits(xs);
        pow_log<B>(b, ixs, shift, lh, ll, l4, r3, pl);
        const auto eh   = b.mul(y, lh);
        const auto fast = pow_exp<B>(b, eh, pow_el<B>(b, y, lh, eh, ll, l4, r3, pl));
        const auto dmin = b.k(0x1.fffffffffffffp-1023);                 // the largest subnormal
        const auto ok   = b.mul(b.mul(flag_lt<B>(b, dmin, x), flag_lt<B>(b, x, b.k(std::numeric_limits<double>::infinity()))),
                                flag_lt<B>(b, pow_reach<B>(b, y, eh), b.k(704.5)));
        pow_log_wide<B>(b, ixs, shift, yr, tr);
        const auto eh2  = b.mul(y, yr);
        const auto el2  = b.fma(y, tr, b.fma(y, yr, b.neg(eh2)));
        const auto wide = pow_exp_wide<B>(b, eh2, el2);
        return pow_specials<B>(b, x, y, b.select_lt(b.k(0.5), ok, fast, wide));
    }

    /// `pow_wide` behind a call, for `pow_core`'s rare arm. Inlined, the arm's local arrays (`gather_adjacent`) gave the
    /// ordinary path a stack frame, a stack protector and spills of its constants on every vector, and it was the same
    /// path for the lanes that need nothing of the arm. The values cross the call in registers, and the result is that
    /// of `pow_wide` (the same operations).
    template<ArithBackend B>
    [[gnu::noinline, gnu::cold]] typename B::val pow_wide_call(B b, typename B::val x, typename B::val y) {
        return pow_wide<B>(b, x, y);
    }

    /// x^y, gradual underflow and overflow included: e^(y log x) from `pow_log` (hi, lo and the polynomial of the rest,
    /// 8 buckets), the product y log x as hi + el with the error of y hi from an fma (`pow_el`), `pow_exp` (8 entries) and
    /// the special cases of C (`pow_specials`). No gather and no table in memory: the three columns of the logarithm and the
    /// one of the exponential are registers (`lookup8_bits`), the longest dependency chain about 65 cycles of fma, add and
    /// permute latency (a Cascade Lake Xeon runs it at the speed of that chain; SVML's default tier, 1.0 ULP, takes about
    /// as long).
    ///
    /// Max error 1.35 ULP on the lanes that this path takes (dense scans against binary128 over eleven regions plus |y|
    /// in [100, 128), in `tools/dev.sh scan`, and `Math.PowAccuracyInEveryRegion`): 0.5 ULP of the final rounding, 0.5
    /// of the table of 2^(j/8) without its tail, 0.14 of the exponential's polynomial, and up to 0.35 of the logarithm
    /// times |y| / 128 (the error of the logarithm, 2^-61.7, is multiplied by y). 3.5 ULP is the limit that was asked.
    /// SVML's default tier and glibc's libmvec are at 1.0 to 1.09 ULP. The accurate path (`pow_wide`) has 0.55.
    ///
    /// The computation is right for x in [DBL_MIN, DBL_MAX], |y| < 128 and |y log x| < 704.5 - |y| 5.5 (`pow_reach`: a
    /// reach of the pair, not the least bound), and it is all that most lanes need. When some lane is outside that (x =
    /// +-0, infinite, NaN, negative or subnormal; y infinite or NaN; a larger y or a result beyond 2^1016 or below 2^-1016),
    /// `pow_wide` gives every lane its result, the ordinary ones the same bits.
    template<ArithBackend B>
    VX_INLINE typename B::val pow_core(B b, typename B::val x, typename B::val y) {
        const auto ix = b.to_bits(x);
        typename B::val lh, ll, l4, r3, pl;
        pow_log<B>(b, ix, b.k(0.0), lh, ll, l4, r3, pl);
        const auto eh = b.mul(y, lh);
        // One test for both conditions, as the sign bit of an integer. bits(x) + 0x7ff0... as a signed integer is below
        // -2^53 exactly for the x of [DBL_MIN, DBL_MAX] (as in `log_family`), that is: it is negative, and still
        // negative with 2^53 added. The bits of a reach compare as the numbers do (it is not negative, and a NaN is
        // above 704.5), so the difference of the bits is negative exactly when the reach is below 704.5. The sign bit of
        // the AND of the three is set when all hold.
        const auto ax_  = b.iadd(ix, kbits<0x7ff0000000000000ULL>(b));
        const auto okx  = b.iand(ax_, b.iadd(ax_, kbits<1ULL << 53>(b)));
        const auto okq  = b.isub(b.to_bits(pow_reach<B>(b, y, eh)), kbits<std::bit_cast<std::uint64_t>(704.5)>(b));
        const bool ordinary = b.all_bits_slt(b.iand(okx, okq), kbits<0>(b));
        if (!ordinary) [[unlikely]] return pow_wide_call<B>(b, x, y);
        return pow_exp<B>(b, eh, pow_el<B>(b, y, lh, eh, ll, l4, r3, pl));
    }

    /// e^x - 1 for |x| <= 709 (the caller covers the rest), max error 2.2 ULP. For a NaN the result is a NaN.
    ///
    /// The design of ARM's optimized-routines (MIT, math/aarch64/advsimd/v_expm1_inline.h), reimplemented: x = n ln2 +
    /// f with n = round(x / ln2) and ln2 in two parts, |f| <= ln2/2, and e^x - 1 = 2^n (e^f - 1) + (2^n - 1) with e^f -
    /// 1 = f + f^2 Q(f), Q of degree 9 (expfam_coeffs.hpp, 0.31 x 2^-53 relative). No table (a table of 2^(i/8) has a
    /// rounding error that, near x = 0, would be larger than the result) and no division. One fma for the sum. The
    /// polynomial runs as independent pairs (`horner_pairs`): the same fmas as Horner's rule in half the depth. 2^n is
    /// the exponent field, n in [-1023, 1023] (2^-1023 comes out as 0, where the result is -1 anyway).
    template<ArithBackend B>
    VX_INLINE typename B::val expm1_reduced(B b, typename B::val x) {
        namespace E = poly::expfam;
        // The shift is 1.5 2^52 + 1023, so that the low bits of z are n + 1023, the exponent field of 2^n (the mantissa
        // field is 2^51 + 1023 + n: its low twelve bits are 1023 + n, in [0, 2047] for |x| <= 709): 2^n is one shift.
        const auto shift = b.k(0x1.8p52 + 1023.0);
        const auto z = b.fma(x, b.k(0x1.71547652b82fep0), shift);       // round(x / ln2) + 1023 in the low bits
        const auto n = b.sub(z, shift);
        auto f = b.fma(n, b.k(-0x1.62e42fefa39efp-1), x);               // exact while |n| < 2^11: ln2_hi has 53 bits
        f = b.fma(n, b.k(-0x1.abc9e3b39803fp-56), f);
        const auto f2 = b.mul(f, f);
        const auto p  = b.fma(f2, horner_pairs<B>(b, f, f2, E::expm1_q), f);        // e^f - 1
        const auto t = b.from_bits(b.ishl(b.to_bits(z), 52));           // 2^n (2^-1023 comes out as 0)
        return b.fma(p, t, b.sub(t, b.k(1.0)));
    }

    /// tanh(x), max error 2.7 ULP (measured). Exactly odd: tanh(+-0) = +-0, +-inf gives +-1, NaN gives NaN.
    ///
    /// ARM's design (optimized-routines, math/aarch64/advsimd/tanh.c), reimplemented: with q = e^(2|x|) - 1,
    /// tanh|x| = q / (q + 2), one division and no cancellation. The argument is the polynomial's own: with g = |x| - n
    /// ln2/2 the series is in g (expfam_coeffs.hpp, `expm1_q2`), so 2|x| is never formed, and 2^(n+1) comes from the
    /// exponent field at no cost. |x| is clamped to 20, where q + 2 = q to double precision and the quotient is 1
    /// (tanh rounds to 1 from 19.06 on).
    template<ArithBackend B>
    VX_INLINE typename B::val tanh_core(B b, typename B::val x) {
        namespace E = poly::expfam;
        const auto a     = b.min(b.k(20.0), b.abs(x));                  // a NaN stays one: min returns its second operand
        const auto shift = b.k(0x1.8p52);
        const auto z = b.fma(a, b.k(0x1.71547652b82fep1), shift);       // round(2 a / ln2) in the low bits
        const auto n = b.sub(z, shift);
        auto g = b.fma(n, b.k(-0x1.62e42fefa39efp-2), a);               // a - n ln2/2, |g| <= ln2/4
        g = b.fma(n, b.k(-0x1.abc9e3b39803fp-57), g);
        const auto g2 = b.mul(g, g);
        const auto p  = b.fma(g2, horner_pairs<B>(b, g, g2, E::expm1_q2), g);       // (e^(2g) - 1) / 2
        const auto t2 = b.from_bits(b.iadd(b.ishl(b.to_bits(z), 52), kbits<0x4000000000000000ULL>(b)));   // 2^(n+1)
        const auto q  = b.fma(p, t2, b.fma(t2, b.k(0.5), b.k(-1.0)));   // e^(2a) - 1 = p 2^(n+1) + (2^n - 1)
        return b.copysign(b.div(q, b.add(q, b.k(2.0))), x);
    }

    /// e^x - 1, max error 2.2 ULP (measured; the polynomial's own is 0.3, the rest is the rounding of the table-free
    /// reduction and of the final sum). Overflows to +inf from 709.78, is -1 below -37.5 (to double precision) and
    /// expm1(+-0) = +-0, tiny x give x. NaN gives NaN.
    ///
    /// `expm1_reduced` up to |x| = 709. Beyond, only on a lane that needs it: e^x of `exp_core` (which overflows right,
    /// and for which the -1 is below its precision) for x > 709, and -1 below -709.
    template<ArithBackend B>
    VX_INLINE typename B::val expm1_core(B b, typename B::val x) {
        auto out = expm1_reduced<B>(b, x);
        const auto ax = b.abs(x);
        if (b.any_lt(b.k(709.0), ax))
            out = b.select_lt(b.k(709.0), ax, b.select_lt(b.k(0.0), x, exp_core<B>(b, x), b.k(-1.0)), out);
        // The sum of a zero f and a zero product is +0 for x = -0: the sign of x is that of the result everywhere else
        // (e^x - 1 is negative for x < 0 and positive for x > 0), so the sign bit of x is or-ed in (two operations at AVX2
        // where `copysign` takes three).
        return b.from_bits(b.ior(b.to_bits(out), b.iand(b.to_bits(x), kbits<0x8000000000000000ULL>(b))));
    }

    /// The repairs of the lanes where u = 1 + x is not a finite positive number: x = -1 gives -inf, x < -1 NaN, x = +inf
    /// itself, NaN NaN. Behind one test that every lane is fine (`all_normal_positive` may only skip work whose result
    /// every lane discards, and each lane is repaired by its own value).
    template<ArithBackend B>
    VX_INLINE typename B::val log1p_repair(B b, typename B::val u, typename B::val x, typename B::val r) {
        if (!b.all_normal_positive(u)) {
            constexpr double inf = std::numeric_limits<double>::infinity();
            r = b.select_lt(u, b.k(std::numeric_limits<double>::min()), b.k(-inf), r);   // x = -1
            r = b.select_lt(u, b.k(0.0), b.k(std::numeric_limits<double>::quiet_NaN()), r);   // x < -1
            r = b.select_lt(b.k(std::numeric_limits<double>::max()), x, x, r);   // x = +inf
            r = keep_nan<B>(b, x, r);
        }
        return r;
    }
    /// log1p(x) for every double, max error 2.2 ULP (dense search, 2 000 000 points an interval: 2.13 in [1, 1e5], 2.05
    /// in [2e-8, 0.01] and in [-0.01, 0.01] with AVX2 and scalar, where the late correction of `log_tab_impl` rounds with
    /// the sum that holds the result, and 1.95 with AVX-512, `log_gm_impl`): log1p(+-0) = +-0 and log1p(x) = x for
    /// |x| < 2^-53, log1p(-1) =
    /// -inf, log1p(x < -1) = NaN, log1p(+inf) = +inf, NaN kept. u = 1 + x rounded, and c = x - (u - 1) what that
    /// rounding lost (exact for -1 < x < 2^53, and beyond that c / u is under 2^-53 and the result over 36 where it
    /// is not needed): log(u + c) is the table logarithm of u (`log_tab_impl`) with c moved into the reduced argument
    /// (z 2^k = u, so r changes by c 2^-k invc: exact to first order in c / u, which is 2^-53, so the error is under
    /// 2^-106). There is no cancellation in 1 + x to repair afterwards and no division. The sign of zero: copysign(r,
    /// x) is r except for x = -0, where the sum of the zeros is +0.
    template<ArithBackend B>
    VX_INLINE typename B::val log1p_core(B b, typename B::val x) {
        const auto u   = b.add(b.k(1.0), x);
        const auto c   = b.sub(x, b.sub(u, b.k(1.0)));                    // what the sum lost
        const auto r   = b.copysign(log_corr<LogBase::Ln, B>(b, u, c), x);
        return log1p_repair<B>(b, u, x, r);
    }
    template<ArithBackend B>
    VX_INLINE typename B::val sqrt_core(B b, typename B::val x) { return b.sqrt(x); }
    /// cbrt(x), max error 2.6 ULP (1.0 where the exponent of |x| is a multiple of 3: 2^(k/3) is then 1); cbrt(+-0) =
    /// +-0, cbrt(+-inf) = +-inf, NaN gives NaN, odd. Not exact on the cubes of integers (a quarter of them come out one
    /// ULP off; glibc's cbrt is off by one ULP there too).
    ///
    /// No division and no table. |x| = m 2^E with m in [1, 2); the exponent is split as E = 3 q + k, k in {-1, 0, 1}
    /// (q = round(E / 3) comes from one fused multiply-add in the 2^52 + 2^51 trick, and 2^q is built from its low
    /// bits), so cbrt|x| = cbrt(m) 2^(k/3) 2^q, with 2^(k/3) a quadratic in k whose three values are doubles (the
    /// rounded 2^(-1/3), 1 and 2^(1/3), which is where the error above 1 ULP comes from).
    /// cbrt(m) = m r0^2 (1 + e)^(-2/3) for r0 ~ m^(-1/3) and e = m r0^3 - 1: r0 is a degree-4 minimax polynomial
    /// (2^-14.7) rounded to a multiple of 2^-17, which makes r0^2 and r0^3 exact, so e carries one rounding only, and
    /// (1 + e)^(-2/3) is its series to e^4 (|e| < 2^-12.9). Every product that feeds a sum is fused. The kernel it
    /// replaces was exp(log|x| / 3) and a Newton step with a division, 4 to 6 times slower.
    /// Zero, subnormal and non-finite lanes are repaired after the fact, behind one test that every lane is normal
    /// (`all_bits_slt` may only skip work whose result every lane discards): a subnormal is scaled by 2^54 and its
    /// cube root by 2^-18.
    template<ArithBackend B>
    VX_INLINE typename B::val cbrt_core(B b, typename B::val x) {
        namespace C = poly::cbrt_;
        const auto ax = b.abs(x);
        // Every lane normal and finite: |x| - DBL_MIN, as an unsigned integer, below inf - DBL_MIN; written as a signed
        // comparison after adding 2^63 to both sides.
        const bool ordinary =
                b.all_bits_slt(b.iadd(b.to_bits(ax), kbits<0x7FF0000000000000ULL>(b)), kbits<0xFFE0000000000000ULL>(b));
        auto xin = ax;
        if (!ordinary) {   // lanes that are not normal take a harmless argument; their results are replaced below
            xin = b.select_lt(ax, b.k(std::numeric_limits<double>::min()), b.mul(ax, b.k(0x1p54)), ax);
            xin = b.select_lt(ax, b.k(std::numeric_limits<double>::infinity()), xin, b.k(1.0));
        }
        const auto bits = b.to_bits(xin);
        // be = the biased exponent, as a double. tm = round(be / 3) + 682 in its low bits (1.5 2^52 above): 2^q is the
        // exponent field round(be / 3) + 682 - 1023 = round(be / 3) - 341, which is round(E / 3) as 1023 = 3 * 341, and
        // k = be - 3 round(be / 3).
        const auto be    = b.sub(b.from_bits(b.iadd(b.ishr(bits, 52), kbits<0x4330000000000000ULL>(b))), b.k(0x1p52));
        const auto magic = b.k(0x1.8p52 + 682.0);
        const auto tm    = b.fma(be, b.k(1.0 / 3.0), magic);
        const auto kk    = b.fma(b.sub(tm, magic), b.k(-3.0), be);
        const auto scale = b.from_bits(b.ishl(b.to_bits(tm), 52));
        const auto m  = b.from_bits(b.iadd(b.iand(bits, kbits<0x000FFFFFFFFFFFFFULL>(b)), kbits<0x3FF0000000000000ULL>(b)));
        const auto cs = b.mul(b.fma(kk, b.fma(kk, b.k(C::B), b.k(C::A)), b.k(1.0)), scale);   // 2^(k/3) 2^q
        // r0 on a grid of 2^-17: the last step adds the shift, which rounds, and the shift is taken off.
        constexpr std::size_t n = std::size(C::R);
        auto p = b.k(C::R[0]);
        for (std::size_t i = 1; i + 1 < n; ++i) p = b.fma(p, m, b.k(C::R[i]));
        const auto r0 = b.sub(b.fma(p, m, b.k(C::R[n - 1] + C::seed_shift)), b.k(C::seed_shift));
        const auto t  = b.mul(r0, r0);                                   // exact
        const auto e  = b.fma(m, b.mul(t, r0), b.k(-1.0));              // m r0^3 - 1, one rounding
        auto q = b.k(C::Q[0]);
        for (std::size_t i = 1; i < std::size(C::Q); ++i) q = b.fma(q, e, b.k(C::Q[i]));
        const auto y0 = b.mul(b.mul(m, t), cs);                          // m r0^2 2^(k/3) 2^q
        auto y = b.fma(b.mul(y0, e), q, y0);
        if (!ordinary) {
            const auto inf = b.k(std::numeric_limits<double>::infinity());
            y = b.select_lt(ax, b.k(std::numeric_limits<double>::min()), b.mul(y, b.k(0x1p-18)), y);
            y = b.select_lt(ax, b.k(std::numeric_limits<double>::denorm_min()), b.k(0.0), y);
            y = b.select_lt(ax, inf, y, b.add(ax, ax));
        }
        return b.copysign(y, x);
    }
    /// e^|x| / 2 for |x| > 20, where e^-|x| is below 2^-57 of it and cosh(x) = |sinh(x)| = e^|x| / 2. Computed as
    /// (h + l) 2^(n-1): exp(|x|) / 2 would overflow from 709.78, one binade before the result does (710.48).
    template<ArithBackend B>
    VX_INLINE typename B::val half_exp_abs(B b, typename B::val x) {
        const auto ax = b.abs(x);
        const auto a  = b.select_lt(b.k(800.0), ax, b.k(800.0), ax);        // inf -> 800 (still overflows); NaN kept
        typename B::val h, l, n;
        exp_pair<B>(b, a, b.k(0.0), h, l, n);
        return scale_pow2<B>(b, b.add(h, l), b.sub(n, b.k(1.0)));
    }
    /// Row numbers of `hyp_pool`, the constants of sinh and cosh: 8/ln2, the rounding shift, -ln2/8 in two parts, the odd
    /// part of the exp polynomial `exp_g` (6 rows), `sinh_small` (5), 1/4 and 704^2.
    namespace hyp_k {
        inline constexpr std::size_t inv_ln2_8 = 0, shift = 1, ln2_8 = 2, g = 4, small = 10, quarter = 15, limit2 = 16, count = 17;
    }
    inline constexpr auto hyp_pool = [] {
        namespace E = poly::expfam;
        double a[hyp_k::count] = {};
        a[hyp_k::inv_ln2_8] = 0x1.71547652b82fep3;
        a[hyp_k::shift]     = 0x1.8p52;
        a[hyp_k::ln2_8]     = -0x1.62e42fefa39efp-4;
        a[hyp_k::ln2_8 + 1] = -0x1.abc9e3b39803fp-59;
        for (std::size_t i = 0; i < 6; ++i) a[hyp_k::g + i] = E::exp_g[i];
        for (std::size_t i = 0; i < 5; ++i) a[hyp_k::small + i] = E::sinh_small[i];
        a[hyp_k::quarter] = 0.25;
        a[hyp_k::limit2]  = 704.0 * 704.0;
        return ConstPool<hyp_k::count>(a);
    }();

    /// The two exponentials of cosh and sinh from one reduction, x = n ln2/8 + r, |r| <= ln2/16 (x signed): sp = 2^(n/8) / 2
    /// and sm = 2^(-n/8) / 2 from two 8-entry tables of `expfam_coeffs.hpp` (the halves in the tables), and the polynomial
    /// of `exp_core` split into its even and odd parts, e^r - 1 = r + r^2 (ge + r go) and e^-r - 1 = -r + r^2 (ge - r go).
    /// Then e^x/2 = sp (1 + e^r - 1) and e^-x/2 = sm (1 + e^-r - 1), and with ssum = sp + sm, sdif = sp - sm
    ///   cosh = ssum + r sdif + r^2 (ge ssum + r go sdif),  sinh = sdif + r ssum + r^2 (ge sdif + r go ssum).
    /// Negating x negates n and r and swaps sp and sm (the tables are correctly rounded, so 2^(-n/8) / 2 is the same double
    /// both ways), hence sdif and r change sign and ssum does not: every fma below changes sign or keeps it exactly, and
    /// sinh is odd and cosh even to the last bit without `abs` or `copysign`. Valid up to |x| = 704, where the exponent of
    /// 2^(+-n/8) leaves the bits of a normal number: the callers hand the lanes beyond (x^2 above 704^2) to `half_exp_abs`.
    /// `ge` is only the inner step of the even part, fma(g1, r^2, g3): the callers finish it as
    /// fma(ssum r^2, ge, ssum g5) (or sdif), which puts the multiplication by the sum or the difference beside the
    /// polynomial instead of after it (a shorter chain).
    template<ArithBackend B, class P>
    VX_INLINE void exp_halves(B b, const P& kp, typename B::val x, typename B::val& r, typename B::val& r2,
                              typename B::val& ge, typename B::val& go, typename B::val& ssum, typename B::val& sdif) {
        namespace E = poly::expfam;
        namespace H = hyp_k;
        const auto shift = kp(H::shift);
        const auto z     = b.fma(x, kp(H::inv_ln2_8), shift);          // x 8/ln2 + 1.5 2^52: n in the low bits
        const auto u     = b.to_bits(z);
        const auto n     = b.sub(z, shift);                             // round(x 8/ln2), exact
        r = b.fma(n, kp(H::ln2_8), x);                                  // ln2/8 in two parts
        r = b.fma(n, kp(H::ln2_8 + 1), r);
        r2 = b.mul(r, r);
        const auto sh = b.ishl(u, 49);
        ge = b.fma(kp(H::g + 1), r2, kp(H::g + 3));
        go = b.fma(b.fma(kp(H::g), r2, kp(H::g + 2)), r2, kp(H::g + 4));
        const auto sp = b.from_bits(b.iadd(b.lookup8_bits(E::exp_half_p, u), sh));   // 2^(n/8) / 2
        const auto sm = b.from_bits(b.isub(b.lookup8_bits(E::exp_half_m, u), sh));   // 2^(-n/8) / 2
        ssum = b.add(sp, sm);
        sdif = b.sub(sp, sm);
    }
    /// sinh(x), max error 1.9 ULP (measured; 1.5 above 20). Exactly odd; sinh(+-0) = +-0, overflows to +-inf from |x| = 710.48.
    ///
    /// No division: sinh = sdif + r ssum + r^2 (ge sdif + r go ssum) of `exp_halves`, from |x| = 1/2 on, where the
    /// difference of the two table values loses at most 2.2 times their rounding. Below 1/2 the odd series x + x^3 P(x^2)
    /// (degree 4 in x^2) takes over; both are computed and one selected. Above 704 `half_exp_abs`.
    template<ArithBackend B>
    VX_INLINE typename B::val sinh_core(B b, typename B::val x) {
        namespace H = hyp_k;
        const auto kp = b.pool(hyp_pool);
        typename B::val r, r2, ge, go, ssum, sdif;
        exp_halves<B>(b, kp, x, r, r2, ge, go, ssum, sdif);
        const auto rs   = b.mul(r, ssum);
        const auto big  = b.fma(r2, b.fma(rs, go, b.fma(b.mul(sdif, r2), ge, b.mul(sdif, kp(H::g + 5)))), b.fma(r, ssum, sdif));
        const auto s    = b.mul(x, x);
        const auto small = b.fma(b.mul(x, s), horner_pairs_k<H::small, 5>(b, kp, s, b.mul(s, s)), x);
        auto out = b.select_lt(s, kp(H::quarter), small, big);
        if (b.any_lt(kp(H::limit2), s))
            out = b.select_lt(kp(H::limit2), s, b.copysign(half_exp_abs<B>(b, x), x), out);
        return out;
    }
    /// cosh(x), max error 1.9 ULP (measured; 1.5 above 20). Exactly even; cosh(+-0) = 1. cosh = ssum + r sdif + r^2 (ge ssum + r go sdif)
    /// of `exp_halves`: no division, the sum of two positive terms. Above 704, e^|x| / 2 of `half_exp_abs`.
    template<ArithBackend B>
    VX_INLINE typename B::val cosh_core(B b, typename B::val x) {
        namespace H = hyp_k;
        const auto kp = b.pool(hyp_pool);
        typename B::val r, r2, ge, go, ssum, sdif;
        exp_halves<B>(b, kp, x, r, r2, ge, go, ssum, sdif);
        const auto rd  = b.mul(r, sdif);
        auto out = b.fma(r2, b.fma(rd, go, b.fma(b.mul(ssum, r2), ge, b.mul(ssum, kp(H::g + 5)))), b.fma(r, sdif, ssum));
        const auto s = b.mul(x, x);
        if (b.any_lt(kp(H::limit2), s)) out = b.select_lt(kp(H::limit2), s, half_exp_abs<B>(b, x), out);
        return out;
    }
    /// 2^-Halvings / q to within 5.1% for q = 0 (a large finite number) and every positive normal q: the bits of the
    /// quotient are about a constant minus the bits of q (the exponent is negated, the significand is a piecewise-linear
    /// 1 / m). 0x7FDE6238DA3C2118 minimises the relative error of 1 / q; one binade less (2^52 off the constant) is
    /// the half.
    template<int Halvings, ArithBackend B>
    VX_INLINE typename B::val reciprocal_rough(B b, typename B::val q) {
        return b.from_bits(b.isub(kbits<0x7FDE6238DA3C2118ULL - (static_cast<std::uint64_t>(Halvings) << 52)>(b), b.to_bits(q)));
    }
    /// `-reciprocal_rough<Halvings>(q)`: the same bits with the sign set (the constant plus 2^63, no borrow reaches it),
    /// for a remainder computed with the opposite sign.
    template<int Halvings, ArithBackend B>
    VX_INLINE typename B::val negative_reciprocal_rough(B b, typename B::val q) {
        return b.from_bits(b.isub(kbits<0xFFDE6238DA3C2118ULL - (static_cast<std::uint64_t>(Halvings) << 52)>(b), b.to_bits(q)));
    }
    /// The result of asinh and acosh for an argument above 2^510, where 2 x^2 would overflow: log(x) + ln 2, which they
    /// are there to within 2^-1000. Applied to the lanes above 2^510 (so every lane has one value, whatever the lanes
    /// beside it), after a test that every lane is below it (and so, being positive, a number).
    template<ArithBackend B>
    VX_INLINE typename B::val hyperbolic_huge(B b, typename B::val a, typename B::val r) {
        return b.select_lt(b.k(0x1p510), a, b.add(log_core<B>(b, a), b.k(poly::k_ln2)), r);
    }
    /// asinh(x) = copysign(log(|x| + sqrt(|x|^2 + 1)), x), max error 2.3 ULP (dense search, 2 000 000 points an interval:
    /// 2.25 on [-3, 3], 1.77 on [3, 1e8]).
    ///
    /// With y = |x| + sqrt(|x|^2 + 1), y^2 = 1 + 2 |x| y, so asinh(x) = log1p(w) / 2 with w = 2 |x| y. That w is as exact
    /// as y is in relative terms, where log(y) would need y to 2^-53 absolute (y is 1 + |x| for small |x|, which asks
    /// for a double-double square root, with a division for its correction). So y = yh + yl is the sum of q = sqrt(s),
    /// s = 1 + |x|^2 (one fma), and |x|, with what the sum lost (Fast2Sum: q >= |x|) and the rounding of the root: s - q^2
    /// is exact (an fma) and sqrt(s) = q + (s - q^2) / (2 q), where the quotient is needed to 5% only (it is below
    /// 2^-53 q, and the result takes it at a relative 2^-53: `negative_reciprocal_rough`). The logarithm of u = 1 + 2 |x| yh and
    /// what that sum lost, the rounding of the product and 2 |x| yl, are then the table logarithm of `log_tab_impl`,
    /// with the half of the logarithm in the constants (`Half`: each one is exactly half of `Ln`'s). asinh(+-0) = +-0 and asinh(x) = x for tiny x come out of the arithmetic.
    ///
    /// Above 2^510 (where w overflows at 2^511) and for +-inf and NaN `hyperbolic_huge` takes over, behind one test that
    /// every lane is below it. A NaN gives NaN, an infinity log(inf) + ln 2 = inf.
    template<ArithBackend B>
    VX_INLINE typename B::val asinh_core(B b, typename B::val x) {
        const auto one = b.k(1.0);
        const auto ax  = b.abs(x);
        const auto s   = b.fma(ax, ax, one);
        const auto q   = b.sqrt(s);
        const auto ns  = b.neg(s);                                           // while the root is computed
        const auto h   = b.mul(b.fma(q, q, ns), negative_reciprocal_rough<1, B>(b, q));   // sqrt(s) = q + h, (q^2 - s) / (-2 q)
        const auto yh  = b.add(q, ax);
        const auto yl  = b.add(b.sub(ax, b.sub(yh, q)), h);
        const auto n2  = b.add(ax, ax);
        // 1 + w = 1 + 2 |x| (yh + yl) = u + c: u = 1 + n2 yh rounded once, and c what that lost (n2 yh - (u - 1) in one
        // fma: u - 1 is exact) plus n2 yl.
        const auto u   = b.fma(n2, yh, one);
        const auto nm  = b.sub(one, u);
        const auto c   = b.fma(n2, yl, b.fma(n2, yh, nm));
        auto r = log_corr<LogBase::Half, B>(b, u, c);
        if (!b.all_bits_slt(b.to_bits(ax), kbits<0x5FD0000000000000ULL>(b))) {   // every lane below 2^510 (and a number)
            r = hyperbolic_huge<B>(b, ax, r);
            r = keep_nan<B>(b, x, r);
        }
        return b.copysign(r, x);
    }
    /// acosh(x) = log(x + sqrt(x^2 - 1)) for x >= 1, max error 2.3 ULP (dense search, 2 000 000 points an interval:
    /// 2.31 on [1, 3], 2.26 on 1 + t); x < 1 gives NaN.
    ///
    /// As `asinh_core`: y = x + Q, Q = sqrt(x^2 - 1), and y^2 = 1 + 2 Q y, so acosh(x) = log1p(w) / 2 with w = 2 Q y: a
    /// product, whose two factors are known to a relative 2^-53 and whose rounding an fma recovers (the difference
    /// 2 (x y - 1) that comes out of y^2 = 2 x y - 1 would lose its leading digits next to x = 1, where y = 1 + Q). Q is
    /// q = sqrt(s), s = (x - 1)^2 + 2 (x - 1) = x^2 - 1 (one fma, x - 1 exact), plus the half of h2 = (s - q^2) / q
    /// (the exact remainder of the root over the rough reciprocal of q); y = yh + ey + h2 / 2 with Fast2Sum for the
    /// sum (x > q); so w = 2 q yh + (2 q ey + h2 (q + yh)) to first order in the small terms. For x = 1, q = 0 and
    /// its reciprocal is a large finite number: the correction is 0 times that.
    ///
    /// Outside [1, 2^510] a lane repairs after the fact, behind one test of every lane: x < 1 gives NaN (not only where
    /// sqrt does: for x <= -1 s is positive, and so is the sum), above 2^510 `hyperbolic_huge`, NaN NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val acosh_core(B b, typename B::val x) {
        const auto one = b.k(1.0);
        const auto t   = b.add(x, b.k(-1.0));
        const auto s   = b.fma(t, t, b.fma(x, b.k(2.0), b.k(-2.0)));   // 2 (x - 1) beside x - 1, not after it
        const auto q   = b.sqrt(s);
        const auto ns  = b.neg(s);
        const auto h2  = b.mul(b.fma(q, q, ns), negative_reciprocal_rough<0, B>(b, q));   // (q^2 - s) / (-q)
        const auto yh  = b.add(x, q);
        const auto ey  = b.sub(q, b.sub(yh, x));
        const auto p   = b.add(q, q);
        const auto u   = b.fma(p, yh, one);
        const auto nm  = b.sub(one, u);
        const auto ca  = b.fma(p, yh, nm);                                // what u = 1 + p yh lost
        const auto c   = b.add(ca, b.fma(p, ey, b.mul(h2, b.add(q, yh))));
        auto r = log_corr<LogBase::Half, B>(b, u, c);
        // Every lane in [1, 2^510): bits(x) + 2^62 + 2^52 (so that 1.0 gets 2^63, and a signed comparison orders as an
        // unsigned one) is below the same for 2^510.
        if (!b.all_bits_slt(b.iadd(b.to_bits(x), kbits<0x4010000000000000ULL>(b)), kbits<0x9FE0000000000000ULL>(b))) {
            r = hyperbolic_huge<B>(b, x, r);
            r = b.select_lt(x, b.k(1.0), b.k(std::numeric_limits<double>::quiet_NaN()), r);
            r = keep_nan<B>(b, x, r);
        }
        return r;
    }
    /// atanh(x) = copysign(log((1 + |x|) / (1 - |x|)) / 2, x), max error 2.0 ULP (dense search, 2 000 000 points an interval:
    /// 2.01 on [-0.99, 0.99], 1.77 on 1 - t); exactly odd; |x| = 1 gives +-inf (the
    /// quotient is +inf), |x| > 1 gives NaN (the quotient is negative), NaN gives NaN and atanh(+-0) = +-0.
    ///
    /// u = np / d with np = 1 + |x| and d = 1 - |x|, rounded, would pass the roundings of np, of d (up to one ULP each)
    /// and of the division (half) on to the logarithm, which has two ULP of its own, and for a small x those are all
    /// the result has (u is 1 + 2 |x| rounded): the logarithm is taken of u + c with c = (np + enp - u (d + dl)) / d,
    /// where enp = 1 + |x| - np and dl = 1 - |x| - d are exact (Fast2Sum), np - u d is the exact remainder of the
    /// division (an fma), and 1 / d = (u + 1) / 2 (so that the correction needs no division). The logarithm of the
    /// quotient replaces log1p(2 |x| / (1 - |x|)): one operation less ahead of the logarithm, the sum 1 + v with its
    /// error gone. Where u is not a positive finite number (|x| >= 1, NaN) `log1p_repair` takes the lane. The division
    /// stays: a difference of two logarithms, and a quotient from a seed and Newton steps (vrcp14pd on AVX-512), were
    /// 10 to 40% slower on a Cascade Lake Xeon (docs/kernel_perf_guide.md). Taking `|x|` first costs 3% on AVX-512 and
    /// gives exactly odd results.
    template<ArithBackend B>
    VX_INLINE typename B::val atanh_core(B b, typename B::val x) {
        const auto one = b.k(1.0);
        const auto ax  = b.abs(x);
        const auto np  = b.add(one, ax);
        const auto enp = b.sub(ax, b.sub(np, one));               // np + enp = 1 + |x| exactly
        const auto d   = b.sub(one, ax);
        const auto dl  = b.sub(b.sub(one, d), ax);                // d + dl = 1 - |x| exactly
        const auto u   = b.div(np, d);
        const auto e   = b.fma(b.neg(u), d, np);                  // np - u d, exact
        const auto g   = b.add(b.fma(b.neg(u), dl, e), enp);      // (1 + |x|) - u (1 - |x|)
        const auto c   = b.mul(g, b.fma(u, b.k(0.5), b.k(0.5)));  // g / (1 - |x|), 1 / (1 - |x|) = (u + 1) / 2
        const auto r   = log_corr<LogBase::Half, B>(b, u, c);
        return b.copysign(log1p_repair<B>(b, u, u, r), x);
    }

    /// erfc(x), max error 1.48 ULP (dense search, tests/vx/test_math.cpp): a table of erfc and its derivative on the
    /// grid k / 256 up to 6 (3074 doubles in pairs, 24.6 KB) and the series of degree 6 (`gauss_grid`), on |x|; for
    /// x < 0 the result is 2 - erfc(|x|). No gather instruction (`lookup_rows`), and no branch on a value in the table
    /// path: the grid is fine enough that the series needs no extra term anywhere (its truncation relative to erfc,
    /// which grows with x, is below 0.1 ULP at 6). Above 6, where the table ends, `erfc_tail` (fdlibm's tail, 0.76
    /// ULP) takes the lanes that need it, behind `any_lt`. For x below -6 the table is clamped at 6, where 2 - erfc is
    /// 2 to within half an ULP. erfc(-inf) = 2, erfc(+inf) = +0 (the tail clamps |x| at 27.5, where erfc is already
    /// +0), NaN gives NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val erfc_core(B b, typename B::val x) {
        namespace T = poly::gauss_tab;
        const auto ax = b.abs(x);
        const auto a  = b.min(b.k(T::erfc_r_max), ax);          // a NaN stays one: vminpd gives its second operand
        typename B::val kd, d;
        typename B::bits row;
        gauss_grid<B>(b, a, T::erfc_g, kd, d, row);
        const auto tv = b.template lookup_rows<2, static_cast<unsigned>(T::erfc_k_max) + 1, 1>(T::erfc_tab, row);
        const auto hi = tv[0], sc = tv[1];                      // sc is negative: erfc decreases
        const auto s   = b.mul(kd, kd);
        const auto acc = gauss_series<B, T::erfc_series>(b, kd, s, d);
        auto pos = b.fma(b.mul(sc, d), acc, hi);                // erfc(|x|)
        if (b.any_lt(b.k(T::erfc_r_max), x)) {
            auto at = b.select_lt(b.k(27.5), ax, b.k(27.5), ax);   // keeps a*a finite; the lanes below 6 discard it
            at = b.select_lt(at, b.k(1.25), b.k(1.25), at);
            pos = b.select_lt(b.k(T::erfc_r_max), x, erfc_tail<B>(b, at), pos);
        }
        return b.select_lt(x, b.k(0.0), b.sub(b.k(2.0), pos), pos);
    }

    /// The standard normal density, exp(-x^2 / 2) / sqrt(2 pi). The square is taken exactly and the constant applied
    /// as a pair, so the result is the rounding of one product. +0 from |x| = 38.6 on; NaN gives NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val normal_pdf_core(B b, typename B::val x) {
        const auto ax    = b.abs(x);
        const auto a     = b.select_lt(b.k(39.0), ax, b.k(39.0), ax);     // keeps the square finite, and NaN
        const auto sq    = b.mul(a, a);
        const auto sq_lo = b.fma(a, a, b.neg(sq));
        typename B::val h, l, n;
        exp_pair<B>(b, b.mul(b.k(-0.5), sq), b.mul(b.k(-0.5), sq_lo), h, l, n);
        // (c + c_tail)(h + l), dropping c_tail * l.
        const auto c  = b.k(poly::k_inv_sqrt_2pi);
        const auto p  = b.mul(c, h);
        auto t = b.fma(c, h, b.neg(p));
        t = b.fma(c, l, t);
        t = b.fma(b.k(poly::k_inv_sqrt_2pi_tail), h, t);
        return scale_pow2<B>(b, b.add(p, t), n);
    }

    /// P(Z <= -a) for 1.7677669 <= a <= 39 (the caller clamps), Z a standard normal: fdlibm's tail of
    /// erfc(a / sqrt2) / 2, e^(-a^2/2 - 0.5625 + R/S) / (sqrt2 a), with a^2 taken exactly, the exponent summed by
    /// `erfc_tail_exp`, and 1/sqrt2 and 1/a as pairs. a / sqrt2 only selects the rational and gives its argument
    /// 2/a^2, where a rounding error is harmless: the exponent uses `a` itself.
    template<ArithBackend B>
    VX_INLINE typename B::val normal_cdf_tail(B b, typename B::val a) {
        const auto one  = b.k(1.0);
        const auto c_hi = b.k(poly::k_inv_sqrt2), c_lo = b.k(poly::k_inv_sqrt2_tail);
        const auto sq    = b.mul(a, a);
        const auto sq_lo = b.fma(a, a, b.neg(sq));
        const auto inv   = b.div(one, a);
        const auto rem   = b.fma(b.neg(inv), a, one);          // exact: 1 - inv a
        const auto ii    = b.mul(inv, inv);
        const auto t     = erfc_tail_ratio<B>(b, b.mul(a, c_hi), b.add(ii, ii));    // 1 / (a / sqrt2)^2 = 2 / a^2
        typename B::val h, l, n;
        erfc_tail_exp<B>(b, b.mul(b.k(0.5), sq), b.mul(b.k(0.5), sq_lo), t, h, l, n);
        // (h + l) (c_hi + c_lo) / a, with 1/a = inv + inv rem
        const auto ch = b.mul(c_hi, inv);
        const auto cl = b.fma(c_hi, b.mul(inv, rem), b.fma(c_lo, inv, b.fma(c_hi, inv, b.neg(ch))));
        const auto q  = b.mul(h, ch);
        const auto ql = b.fma(h, cl, b.fma(l, ch, b.fma(h, ch, b.neg(q))));
        return scale_pow2<B>(b, b.add(q, ql), n);
    }

    /// The standard normal distribution function, max error 1.53 ULP (dense search, tests/vx/test_math.cpp): a table of
    /// Q(r) = Phi(-r) and its derivative on the grid k / 128 from 0 to 8.375 (2146 doubles in pairs, 17.2 KB) and the
    /// series of degree 6 (`gauss_grid`), on |x|: Phi(x) = Q(|x|) for x < 0 and 1 - Q(|x|) for x >= 0, one select. No
    /// gather instruction (`lookup_rows`), and no branch on a value in the table path (the grid is fine enough that the
    /// series needs no extra term in the tail, where Phi is small and the truncation counts for most). |x| is clamped
    /// to 8.375, where Q rounds to 0 in 1 - Q from 8.3 on. Below -8, where the table ends, `normal_cdf_tail` (fdlibm's
    /// tail of erfc, 0.7 ULP, down to -38.5, +0 beyond) takes the lanes that need it, behind `any_lt`. Phi(-inf) = +0,
    /// Phi(+inf) = 1, NaN gives NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val normal_cdf_core(B b, typename B::val x) {
        namespace T = poly::gauss_tab;
        const auto ax = b.abs(x);
        const auto a  = b.min(b.k(T::cdf_r_max), ax);           // a NaN stays one: vminpd gives its second operand
        typename B::val kd, d;
        typename B::bits row;
        gauss_grid<B>(b, a, T::cdf_g, kd, d, row);
        const auto tv = b.template lookup_rows<2, static_cast<unsigned>(T::cdf_k_max) + 1, 1>(T::cdf_tab, row);
        const auto hi = tv[0], sc = tv[1];                      // sc is negative: Q decreases
        const auto s   = b.mul(kd, kd);
        const auto acc = gauss_series<B, T::cdf_series>(b, kd, s, d);
        const auto pos = b.fma(b.mul(sc, d), acc, hi);          // Q(|x|) = Phi(-|x|)
        auto out = b.select_lt(x, b.k(0.0), pos, b.sub(b.k(1.0), pos));
        if (b.any_lt(x, b.k(-T::cdf_r_min))) {
            // |x| in the domain of the tail (1.7677669 .. 39); the lanes above -cdf_r_min discard the result.
            auto at = b.select_lt(b.k(39.0), ax, b.k(39.0), ax);
            at = b.select_lt(at, b.k(1.7677669), b.k(1.7677669), at);
            out = b.select_lt(x, b.k(-T::cdf_r_min), normal_cdf_tail<B>(b, at), out);
        }
        return out;
    }

    /// AS241 central branch; `q` = p - 0.5, `r` = 0.180625 - q*q. The one body of the rational: `vx::math::normal_inv`
    /// runs it through `BatchOps`. Explicit fmas keep the bits identical at every optimization level.
    template<ArithBackend B>
    VX_INLINE typename B::val as241_central_core(B b, typename B::val q, typename B::val r) {
        namespace A = poly::ninv_as241_;
        auto n = b.k(A::A7);
        n = b.fma(n, r, b.k(A::A6));
        n = b.fma(n, r, b.k(A::A5));
        n = b.fma(n, r, b.k(A::A4));
        n = b.fma(n, r, b.k(A::A3));
        n = b.fma(n, r, b.k(A::A2));
        n = b.fma(n, r, b.k(A::A1));
        n = b.fma(n, r, b.k(A::A0));
        auto d = b.k(A::B7);
        d = b.fma(d, r, b.k(A::B6));
        d = b.fma(d, r, b.k(A::B5));
        d = b.fma(d, r, b.k(A::B4));
        d = b.fma(d, r, b.k(A::B3));
        d = b.fma(d, r, b.k(A::B2));
        d = b.fma(d, r, b.k(A::B1));
        d = b.fma(d, r, b.k(1.0));
        return b.mul(q, b.div(n, d));
    }

    /// AS241 tail magnitude |z| from `r0` = sqrt(-log(up)), `up` = min(p, 1-p): the C/D rational for r0 <= 5, E/F
    /// above. The logarithm is the caller's, so the library can use its own.
    template<ArithBackend B>
    VX_INLINE typename B::val as241_tail_rational_core(B b, typename B::val r0) {
        namespace A = poly::ninv_as241_;

        // r <= 5 branch (C/D), argument r - 1.6.
        const auto rc = b.add(r0, b.k(-1.6));
        auto nc = b.k(A::C7);
        nc = b.fma(nc, rc, b.k(A::C6));
        nc = b.fma(nc, rc, b.k(A::C5));
        nc = b.fma(nc, rc, b.k(A::C4));
        nc = b.fma(nc, rc, b.k(A::C3));
        nc = b.fma(nc, rc, b.k(A::C2));
        nc = b.fma(nc, rc, b.k(A::C1));
        nc = b.fma(nc, rc, b.k(A::C0));
        auto dc = b.k(A::D7);
        dc = b.fma(dc, rc, b.k(A::D6));
        dc = b.fma(dc, rc, b.k(A::D5));
        dc = b.fma(dc, rc, b.k(A::D4));
        dc = b.fma(dc, rc, b.k(A::D3));
        dc = b.fma(dc, rc, b.k(A::D2));
        dc = b.fma(dc, rc, b.k(A::D1));
        dc = b.fma(dc, rc, b.k(1.0));
        const auto lo = b.div(nc, dc);

        // r > 5 branch (E/F), argument r - 5.
        const auto re = b.add(r0, b.k(-A::tail_split_r));
        auto ne = b.k(A::E7);
        ne = b.fma(ne, re, b.k(A::E6));
        ne = b.fma(ne, re, b.k(A::E5));
        ne = b.fma(ne, re, b.k(A::E4));
        ne = b.fma(ne, re, b.k(A::E3));
        ne = b.fma(ne, re, b.k(A::E2));
        ne = b.fma(ne, re, b.k(A::E1));
        ne = b.fma(ne, re, b.k(A::E0));
        auto de = b.k(A::F7);
        de = b.fma(de, re, b.k(A::F6));
        de = b.fma(de, re, b.k(A::F5));
        de = b.fma(de, re, b.k(A::F4));
        de = b.fma(de, re, b.k(A::F3));
        de = b.fma(de, re, b.k(A::F2));
        de = b.fma(de, re, b.k(A::F1));
        de = b.fma(de, re, b.k(1.0));
        const auto hi = b.div(ne, de);

        // r0 <= 5 ? lo : hi   (spelled as 5 < r0 ? hi : lo)
        return b.select_lt(b.k(A::tail_split_r), r0, hi, lo);
    }

    /// AS241 tail magnitude |z|; `up` = min(p, 1-p), floored at DBL_MIN by the caller.
    template<ArithBackend B>
    VX_INLINE typename B::val as241_tail_mag_core(B b, typename B::val up) {
        return as241_tail_rational_core<B>(b, b.sqrt(b.neg(log_core<B>(b, up))));
    }

    /// The standard normal quantile of AS241, 4.8 ULP at the worst: the seed of `normal_inv_newton_core` and, in the
    /// wide functions, of the lanes beyond their polynomials.
    /// Branchless: both arms are evaluated, with argument clamps keeping the unselected arm in its domain.
    /// normal_inv_as241_core(0) = -inf, (1) = +inf, NaN outside [0, 1]; below DBL_MIN it is the value at DBL_MIN.
    template<ArithBackend B>
    VX_INLINE typename B::val normal_inv_as241_core(B b, typename B::val p) {
        namespace A = poly::ninv_as241_;
        const auto half = b.k(0.5);
        const auto one = b.k(1.0);
        const auto zero = b.k(0.0);
        const auto dmin = b.k(std::numeric_limits<double>::min());
        // nextafter(1, 0), the largest double below 1 (`1 - eps` is one ulp lower).
        const auto top = b.k(1.0 - 0.5 * std::numeric_limits<double>::epsilon());
        const auto qmax = b.k(A::central_max_q);

        // pc = clamp(p, DBL_MIN, nextafter(1,0))
        auto pc = b.select_lt(p, dmin, dmin, p);
        pc = b.select_lt(top, pc, top, pc);

        const auto q  = b.sub(pc, half);
        const auto aq = b.abs(q);

        // Central arm, |q| <= 0.425, evaluated on min(|q|, 0.425) so
        // `0.180625 - q*q` cannot go negative in a tail lane.
        const auto qc = b.select_lt(aq, qmax, aq, qmax);
        const auto q_signed = b.copysign(qc, q);
        // Explicit fma, so the spelling and not the contraction flags decide the bits.
        const auto out_central =
                as241_central_core<B>(b, q_signed, b.fma(b.neg(qc), qc, b.k(0.180625)));

        // Tail arm: up = min(p, 1-p) floored at DBL_MIN (p == 0 gives |z| ~ 37.5, not NaN)
        // and ceiled at 0.075 so a central lane stays inside the tail domain.
        auto up = b.select_lt(q, zero, pc, b.sub(one, pc));
        up = b.select_lt(up, dmin, dmin, up);
        up = b.select_lt(up, b.k(0.075), up, b.k(0.075));
        const auto out_tail = b.copysign(as241_tail_mag_core<B>(b, up), q);

        // |q| <= 0.425 ? central : tail   (spelled as 0.425 < |q| ? tail : central)
        auto r = b.select_lt(qmax, aq, out_tail, out_central);
        // The ends and outside [0, 1].
        const auto inf = b.k(std::numeric_limits<double>::infinity());
        const auto nan = b.k(std::numeric_limits<double>::quiet_NaN());
        r = b.select_lt(p, b.k(std::numeric_limits<double>::denorm_min()), b.neg(inf), r);   // p <= 0
        r = b.select_lt(top, p, inf, r);                                                       // p >= 1
        r = b.select_lt(p, zero, nan, r);
        r = b.select_lt(one, p, nan, r);
        return keep_nan<B>(b, p, r);
    }

    /// The standard normal quantile by the slow accurate route, the kernel before the polynomial one: the AS241 value
    /// z0 (`normal_inv_as241_core`, 4.8 ULP at the worst) and one Newton step on the distribution function,
    /// z = z0 - (Phi(z0) - p) / phi(z0), with the residual computed so that nothing cancels:
    ///  - in the centre (|p - 1/2| <= 0.425, where AS241 itself is central) it is 0.5 erf(z0 / sqrt2) - (p - 1/2), with
    ///    z0 / sqrt2 as a pair (erf of the high part plus the first-order correction for the low part) and p - 1/2 as
    ///    a pair;
    ///  - in the tails it is Phi(-|z0|) - min(p, 1 - p) with its sign, `normal_cdf_core` being accurate in relative
    ///    terms however small the probability, and 1 - p exact there.
    /// Measured: 2.1 ULP at the worst in the centre, 0.95 in the tails (0.51 below p = 1e-12). `normal_inv_wide_core`
    /// calls it only for the lanes below p = 1e-18 (and 0, 1), which its polynomials do not cover.
    ///
    /// Branchless: both residuals are computed in every lane. normal_inv(0) = -inf, normal_inv(1) = +inf, NaN outside
    /// [0, 1] and for NaN. The accuracy is that of [DBL_MIN, 1 - 2^-53]: for a subnormal p the seed is that of DBL_MIN
    /// (-37.52) and the step moves it by under 0.03, far from the true value (-38.47 at 2^-1074).
    template<ArithBackend B>
    VX_INLINE typename B::val normal_inv_newton_core(B b, typename B::val p) {
        const auto half = b.k(0.5), one = b.k(1.0), zero = b.k(0.0);
        const auto c_hi = b.k(poly::k_inv_sqrt2), c_lo = b.k(poly::k_inv_sqrt2_tail);
        const auto z0 = normal_inv_as241_core<B>(b, p);
        const auto az = b.abs(z0);
        typename B::val q, q_e;
        two_sum<B>(b, p, b.neg(half), q, q_e);                  // p - 1/2 = q + q_e
        const auto aq = b.abs(q);
        // The centre: 0.5 erf(z0 / sqrt2) - (p - 1/2).
        const auto yh = b.mul(z0, c_hi);
        const auto yl = b.fma(z0, c_lo, b.fma(z0, c_hi, b.neg(yh)));
        const auto d  = b.mul(b.k(poly::k_2_over_sqrtpi), exp_neg_taylor<B>(b, b.mul(yh, yh)));
        const auto erf_z = b.fma(d, yl, erf_core<B>(b, yh));
        const auto r_centre = b.sub(b.sub(b.mul(half, erf_z), q), q_e);
        // The tails: P(Z <= -|z0|) - min(p, 1 - p), with the sign of P(Z <= z0) - p: negative for z0 < 0 (p < 1/2)
        // as it stands, and for z0 > 0 the other way round, P(Z <= z0) - p = -(P(Z <= -z0) - (1 - p)).
        const auto up = b.select_lt(q, zero, p, b.sub(one, p));
        const auto at = b.select_lt(b.k(40.0), az, b.k(40.0), az);
        const auto r_up = b.sub(normal_cdf_core<B>(b, b.neg(at)), up);
        const auto r_tail = b.select_lt(q, zero, r_up, b.neg(r_up));
        const auto r = b.select_lt(b.k(0.425), aq, r_tail, r_centre);
        // The density at z0, with |z0| clamped to 38 for p = 0 and 1 (|z0| = inf, residual 0, so the step is 0 there).
        const auto a2  = b.select_lt(b.k(38.0), az, b.k(38.0), az);
        const auto phi = b.mul(b.k(poly::k_inv_sqrt_2pi), exp_core<B>(b, b.mul(b.k(-0.5), b.mul(a2, a2))));
        const auto step = b.select_lt(zero, phi, b.div(r, phi), zero);
        return b.sub(z0, step);
    }

    /// One level of Estrin over constants: element j is c[first + 2j] + c[first + 2j + 1] t, the last odd coefficient
    /// standing alone.
    template<class C, int first, int count, std::size_t J, ArithBackend B>
    VX_INLINE typename B::val estrin_pair(B b, typename B::val t) {
        if constexpr (2 * J + 1 < static_cast<std::size_t>(count))
            return b.fma(b.k(C::c[first + 2 * J + 1]), t, b.k(C::c[first + 2 * J]));
        else
            return b.k(C::c[first + 2 * J]);
    }
    template<class C, int first, ArithBackend B, std::size_t... J>
    VX_INLINE auto estrin_pairs(B b, typename B::val t, std::index_sequence<J...>) {
        constexpr int count = C::degree + 1 - first;
        return std::array<typename B::val, sizeof...(J)>{estrin_pair<C, first, count, J>(b, t)...};
    }
    template<std::size_t N, std::size_t J, ArithBackend B>
    VX_INLINE typename B::val estrin_merge(B b, const std::array<typename B::val, N>& v, typename B::val pw) {
        if constexpr (2 * J + 1 < N)
            return b.fma(v[2 * J + 1], pw, v[2 * J]);
        else
            return v[2 * J];
    }
    template<std::size_t N, ArithBackend B, std::size_t... J>
    VX_INLINE auto estrin_halve(B b, const std::array<typename B::val, N>& v, typename B::val pw,
                                std::index_sequence<J...>) {
        return std::array<typename B::val, sizeof...(J)>{estrin_merge<N, J>(b, v, pw)...};
    }
    /// The Estrin tree over the pairs of one level: each level halves the count and squares the power of t.
    template<std::size_t N, ArithBackend B>
    VX_INLINE typename B::val estrin_combine(B b, const std::array<typename B::val, N>& v, typename B::val pw) {
        if constexpr (N == 1) {
            return v[0];
        } else {
            constexpr std::size_t M = (N + 1) / 2;
            return estrin_combine<M>(b, estrin_halve<N>(b, v, pw, std::make_index_sequence<M>{}), b.mul(pw, pw));
        }
    }

    /// The polynomial c[0] + c0_lo + c[1] t + ... + c[degree] t^degree of `poly::ninv_fit`, t = v scale + shift, in the
    /// form that rounds the large terms least. The head c[0] + c[1] t is kept as an exact pair: the product's rounding
    /// error by one fma, and a Fast2Sum for the add (|c[0]| >= |c[1] t|, which the generator checks). The rest,
    /// c0_lo + t^2 R(t) with R the Estrin tree of c[2..] (degree - 1 fmas and a few squarings), is small, so its own
    /// error does not show, and the one final add is the only rounding of a quantity of the size of the result. Summing
    /// the Estrin tree whole rounds such a quantity once per level, five times for degree 24: that, in the generator's
    /// simulation, is 3.3 of 2^-53 relative error at the worst, 1.9 with the head as one fma and 1.3 with the pair.
    /// No division, no table, no gather: constants only.
    template<class C, ArithBackend B>
    VX_INLINE typename B::val ninv_polynomial(B b, typename B::val v) {
        const auto t  = b.fma(v, b.k(C::scale), b.k(C::shift));
        const auto t2 = b.mul(t, t);
        // c[2..degree] are degree - 1 values, taken in pairs.
        constexpr std::size_t pairs = (static_cast<std::size_t>(C::degree - 1) + 1) / 2;
        const auto r    = estrin_combine<pairs>(b, estrin_pairs<C, 2>(b, t, std::make_index_sequence<pairs>{}), t2);
        const auto tail = b.fma(t2, r, b.k(C::c0_lo));
        const auto p1   = b.mul(b.k(C::c[1]), t);
        const auto e1   = b.fma(b.k(C::c[1]), t, b.neg(p1));
        const auto s    = b.add(b.k(C::c[0]), p1);
        const auto err  = b.sub(p1, b.sub(s, b.k(C::c[0])));
        return b.add(s, b.add(tail, b.add(e1, err)));
    }

    /// -log(q) for a positive normal q, rounded once: the sum hi + lo + r^3 Q of `pow_log`, whose absolute error is below
    /// 2^-61.5, so half an ULP of w where `log_core` has up to 2.4. The polynomials of the wide arms below carry the
    /// error of w into the result (halved in the tails, where z goes as sqrt w, and as dP/dw in the centre): with the
    /// logarithm of `log_core` normal_inv was 3.1 ULP at p = 4.7e-5, with this one it is 2.2. For a q that is not a
    /// positive normal (zero, subnormal, negative, NaN, infinite) the value is finite garbage, which the callers
    /// discard.
    template<ArithBackend B>
    VX_INLINE typename B::val ninv_minus_log(B b, typename B::val q) {
        typename B::val hi, lo, lo4, r3, poly;
        pow_log<B>(b, b.to_bits(q), b.k(0.0), hi, lo, lo4, r3, poly);
        return b.neg(b.add(hi, b.fma(r3, poly, b.add(lo, lo4))));
    }

    /// e^-40 (`poly::ninv_fit::w_tail`): the q = 4 p (1 - p) below which `normal_inv_wide_core` takes the Newton step.
    inline constexpr double k_ninv_q_tail = 0x1.39792499b1a24p-58;

    /// The wide-domain standard normal quantile, and the fallback of `normal_inv_core` for the lanes below its table
    /// (p < 2^-9, p > 1 - 2^-9, the special values): one function of w = -log(1 - x^2), x = 2p - 1 (so 1 - x^2 = 4 p
    /// (1 - p)), after Giles ("Approximating the erfinv function", GPU Gems 2011) but with polynomials fitted here in
    /// double precision (tools/ref/gen_ninv_coeffs.py; Giles' coefficients are single precision):
    ///
    ///     for w <= 6.25 (p in [4.8e-4, 1 - 4.8e-4]):  z = x P(w),   P of degree 24 in w
    ///     for w in (6.25, 40]  (p down to 1e-18):      |z| = Y(sqrt w), Y of degree 28 in sqrt w, the sign of x
    ///     beyond (p < 1e-18, p = 0, 1):                the AS241 seed and Newton step, `normal_inv_newton_core`
    ///
    /// The work is one logarithm (`ninv_minus_log`: eight cells, a polynomial of degree 8, no division), 24 fmas and a
    /// product: no division, no gather, and no Newton step. Every branch skips work whose result every lane discards
    /// (`any_lt`): the tails cost a lane nothing unless some lane of its vector is in one.
    ///
    /// x = 2p - 1 is exact for p >= 1/4, and 4 p (1 - p) = 4 (p - p p) takes one rounding (an fma on the exact
    /// product), so that nothing is lost for p near 1, where 1 - p is exact, nor near 0, where it is 1. Accuracy: see
    /// the table in tests/vx/test_math.cpp (`ErfAndTheNormalFunctionsAreAccurateInEveryInterval`). The logarithm's own
    /// error enters halved in the tails (|z| goes as sqrt w) and as dP/dw in the centre.
    ///
    /// normal_inv(0) = -inf, normal_inv(1) = +inf, NaN outside [0, 1] and for NaN. A subnormal p is below 1e-18: it
    /// takes the Newton path, whose value is that of DBL_MIN (see `normal_inv_newton_core`). The lanes whose q is not a
    /// positive normal number (p outside (0, 1), p subnormal or 0, NaN) are told by q, not by w, which is garbage there.
    template<ArithBackend B>
    VX_INLINE typename B::val normal_inv_wide_core(B b, typename B::val p) {
        namespace F = poly::ninv_fit;
        static_assert(F::w_tail == 40.0);   // k_ninv_q_tail = e^-w_tail
        const auto q = b.mul(b.k(4.0), b.fma(b.neg(p), p, p));
        const auto w = ninv_minus_log<B>(b, q);
        // z = (2p - 1) P = fma(2P, p, -P): one rounding of the exact value, so that x = 2p - 1, which is not exact for
        // p < 1/4, is never rounded on its own.
        const auto pw = ninv_polynomial<F::CentreNormal, B>(b, w);
        auto z = b.fma(b.add(pw, pw), p, b.neg(pw));
        if (b.any_lt(b.k(F::w_centre), w)) {
            const auto mag = ninv_polynomial<F::TailNormal, B>(b, b.sqrt(w));
            z = b.select_lt(b.k(F::w_centre), w, b.copysign(mag, b.fma(b.k(2.0), p, b.k(-1.0))), z);
        }
        // q < e^-40 (w > 40), q = 0 (p = 0 and 1) and q < 0 (p outside [0, 1]): the whole function of the previous
        // design, the Newton step, for those lanes. A NaN p and p = +inf (-p p + p is NaN there) have a NaN q, which
        // no test takes, and a garbage z: the NaN is put back.
        if (b.any_lt(q, b.k(k_ninv_q_tail))) z = b.select_lt(q, b.k(k_ninv_q_tail), normal_inv_newton_core<B>(b, p), z);
        return keep_nan<B>(b, q, z);
    }

    /// The wide-domain erfinv, the fallback of `erfinv_core` for |x| > 0.996 and the special values: exactly odd, x
    /// P(w) for w = -log(1 - x^2) <= 6.25 (|x| <= 0.99902) and Y(sqrt w) beyond, which covers every |x| < 1 (w <= 36.05
    /// at 1 - 2^-53); see `normal_inv_wide_core`, of which this is the same function scaled by 1/sqrt2. 1 - x^2 is one
    /// fma on the exact product, so |x| near 1 (where 1 - |x| is exact and 1 + |x| is about 2) loses nothing.
    /// erfinv(+-1) = +-inf, NaN outside [-1, 1] and for NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val erfinv_wide_core(B b, typename B::val x) {
        namespace F = poly::ninv_fit;
        const auto one = b.k(1.0);
        const auto ax = b.abs(x);
        const auto w = ninv_minus_log<B>(b, b.fma(b.neg(x), x, one));   // garbage for |x| >= 1, replaced below
        auto r = b.mul(x, ninv_polynomial<F::CentreErf, B>(b, w));
        if (b.any_lt(b.k(F::w_centre), w)) {
            const auto mag = ninv_polynomial<F::TailErf, B>(b, b.sqrt(w));
            r = b.select_lt(b.k(F::w_centre), w, b.copysign(mag, x), r);
        }
        // erfinv(+-1) = +-inf, NaN outside [-1, 1].
        r = b.select_lt(ax, one, r, b.copysign(b.k(std::numeric_limits<double>::infinity()), x));
        r = b.select_lt(one, ax, b.k(std::numeric_limits<double>::quiet_NaN()), r);
        return keep_nan<B>(b, x, r);
    }

    /// The polynomial c[0] + v (c[1] + c[2] v + ... + c[11] v^10) of one row of `poly::ninv_rows`: the part after the
    /// constant term, which is the small one (|v| is below an eighth of the variable of its piece), in Estrin form with
    /// the odd coefficients paired first, then one fma on the constant term, so that only the last operation rounds a
    /// quantity of the size of the result.
    template<ArithBackend B>
    VX_INLINE typename B::val ninv_rows_polynomial(B b, const std::array<typename B::val, 12>& c, typename B::val v) {
        const auto v2 = b.mul(v, v);
        const auto v4 = b.mul(v2, v2);
        const auto v8 = b.mul(v4, v4);
        const auto p0 = b.fma(c[2], v, c[1]);
        const auto p1 = b.fma(c[4], v, c[3]);
        const auto p2 = b.fma(c[6], v, c[5]);
        const auto p3 = b.fma(c[8], v, c[7]);
        const auto p4 = b.fma(c[10], v, c[9]);
        const auto q0 = b.fma(p1, v2, p0);
        const auto q1 = b.fma(p3, v2, p2);
        const auto q2 = b.fma(c[11], v2, p4);
        const auto r  = b.fma(q1, v4, q0);
        const auto t  = b.fma(q2, v8, r);
        return b.fma(v, t, c[0]);
    }

    /// Q(u) for u in the first to the last piece of `poly::ninv_rows` (the table `Tab`, whose lowest piece is the
    /// row `Base` of the bits of u shifted by `index_shift`): the piece is named by the exponent and the top mantissa
    /// bits of u, the polynomial of its row is evaluated at v = u - (the centre of the piece), exact. A u beyond the
    /// pieces (below the first, at or above the end, negative, infinite) reads the last row and gives some finite
    /// value or a NaN, which the caller discards or keeps (a NaN u gives a NaN). `Tab` is a template argument so that
    /// AVX-512 can read the rows from registers (`lookup_rows`).
    template<ArithBackend B, std::uint64_t Base, const double* Tab>
    VX_INLINE typename B::val ninv_rows_eval(B b, typename B::val u) {
        namespace R = poly::ninv_rows;
        static_assert(R::degree == 11);
        const auto bits = b.to_bits(u);
        const auto row  = b.isub(b.ishr(bits, R::index_shift), kbits<Base>(b));
        const auto tc   = b.from_bits(b.iadd(b.iand(bits, kbits<R::centre_mask>(b)), kbits<R::centre_half>(b)));
        const auto v    = b.sub(u, tc);
        const auto c = b.template lookup_rows<12, static_cast<unsigned>(R::rows), R::stride_log2, Tab, true>(Tab, row);
        return ninv_rows_polynomial<B>(b, c, v);
    }

    /// The standard normal quantile, by piecewise polynomials (`poly::ninv_rows`, tools/ref/gen_ninv_rows.py): with s =
    /// min(p, 1 - p) (exactly p or exactly 1 - p), sqrt2 erfinv(2 p - 1) = (2 p - 1) Q(s) where Q is a polynomial of
    /// degree 11 on each quarter of each octave of s, from 2^-9 up to 1/2 (p from 0.002 to 0.998, 99.6% of a uniform
    /// p). Q(s) is read off a table row per lane (no gather instruction), evaluated in Estrin form, and the sign comes
    /// with 2 p - 1: the product is one fma, z = (2 Q) p - Q, so that 2 p - 1 is never rounded on its own and
    /// normal_inv(1 - p) = -normal_inv(p) exactly. No logarithm, no division, no square root: about a third of the
    /// instructions and a quarter of the dependent latency of `normal_inv_wide_core`, which takes the lanes below the
    /// table (p < 2^-9 or p > 1 - 2^-9, the special values and the garbage included) behind `any_lt`.
    ///
    /// normal_inv(0) = -inf, normal_inv(1) = +inf, NaN outside [0, 1] and for NaN (a NaN p stays a NaN through every
    /// operation of the main path).
    template<ArithBackend B>
    VX_INLINE typename B::val normal_inv_core(B b, typename B::val p) {
        namespace R = poly::ninv_rows;
        const auto s = b.min(p, b.sub(b.k(1.0), p));   // vminpd: a NaN p gives the second operand, a NaN
        const auto q = ninv_rows_eval<B, R::normal_base, R::normal_rows>(b, s);
        auto z = b.fma(b.add(q, q), p, b.neg(q));
        if (b.any_lt(s, b.k(R::normal_u_min)))
            z = b.select_lt(s, b.k(R::normal_u_min), normal_inv_wide_core<B>(b, p), z);
        return z;
    }

    /// erfinv(x) = x Q(1 - |x|), Q(t) = erfinv(1 - t) / (1 - t) by the same pieces as `normal_inv_core` (t from 2^-8 up
    /// to 1: |x| up to 0.996); the lanes beyond (|x| > 0.996, +-1, outside [-1, 1], infinities) take `erfinv_wide_core`
    /// behind `any_lt`. 1 - |x| is exact for |x| >= 1/2 and rounded below, where Q is nearly flat. Exactly odd, and
    /// erfinv(+-0) = +-0. erfinv(+-1) = +-inf, NaN outside [-1, 1] and for NaN.
    template<ArithBackend B>
    VX_INLINE typename B::val erfinv_core(B b, typename B::val x) {
        namespace R = poly::ninv_rows;
        const auto ax = b.abs(x);
        const auto t  = b.sub(b.k(1.0), ax);
        const auto q  = ninv_rows_eval<B, R::erf_base, R::erf_rows>(b, t);
        auto r = b.mul(x, q);
        // 1 - |x| rounds to 1 for |x| <= 2^-54 (the tie goes to 1), which is past the last piece of the table, where
        // its polynomial is not Q at all (0.8945 where Q(1) = sqrt(pi)/2 = 0.88623). There erfinv(x) is x sqrt(pi)/2
        // to the rounding (the next term is x^2 pi/12, below 2^-107). A clamp of t in front of the table (`min`) costs
        // 4 cycles on the chain of the whole function, 8% at AVX2 on a Cascade Lake and on a Raptor Lake; this test
        // is off the chain, one compare and a branch that only a tiny |x| takes.
        constexpr double k_tiny = 0x1.0000000000001p-54;
        if (b.any_lt(ax, b.k(k_tiny))) r = b.select_lt(ax, b.k(k_tiny), b.mul(x, b.k(0x1.c5bf891b4ef6bp-1)), r);
        if (b.any_lt(t, b.k(R::erf_u_min))) r = b.select_lt(t, b.k(R::erf_u_min), erfinv_wide_core<B>(b, x), r);
        return r;
    }

    /// Above this |x| `sincos_core` leaves Cody-Waite for the Payne-Hanek reduction: the three-part Cody-Waite of
    /// `trig_reduce` gives r to 2^-100 of itself up to here (q is exact: a double-double product) and loses the
    /// quadrant beyond.
    inline constexpr double k_trig_reduction_limit = 0x1p48;

    /// Payne-Hanek reduction of a huge argument: for a finite `x` with 2^48 < x < 2^1024 (the caller passes a harmless
    /// value, say 2^60, in the lanes it does not use) it gives an integer-valued `n` and `r = rh + rl` with
    /// x = n pi/2 + r (mod 2 pi), |r| <= pi/4 (1 + 2^-40). Only n mod 4 is meaningful. The error of `r` is below
    /// 2^-102 (|r| + 2^-41): for every double, the hardest included (|r| = 2^-61 at 6381956970095103 2^797), `r` is
    /// right to 2^-80 of itself. (Measured on 400 of the hardest doubles and 40 000 others against mpmath: 2^-92 of
    /// `r` at worst.) A reduction that adds the order-one terms in double-double would keep about 40 bits there.
    ///
    /// The method, a table of 2/pi indexed by the exponent of x and products of x with a few doubles of it, is that of
    /// SLEEF's `rempi` (src/libm/sleefsimddp.c, Boost Software License). Its table rows, the exact summation and the
    /// error analysis below are vxcore's.
    ///
    /// x = M 2^s with M an integer below 2^53 and s = e - 53 (`e` the exponent of `frexp_parts`). With s = 8j - 4 + b
    /// (b in 0..7) and M' = M 2^b < 2^60 exactly, x 2/pi = M' R_j mod 4 where R_j = 2^(8j-4) 2/pi mod 4 is row j of
    /// the table: r0 + r1 + r2 + r3 (rempi_table.hpp), four doubles of 53 bits that do not overlap, so
    /// M' R_j = sum of M' r_k up to M' 2^-210 < 2^-150. Every product M' r_k is exact as a pair p_k + e_k (a rounded
    /// product and an `fma` of its error). p0 is only needed mod 4. What remains is a sum of terms that are all
    /// exactly known doubles:
    ///
    ///   y0 + e0 + p1                  order one: added by two TwoSums, so without any rounding error, and split into
    ///                                 its nearest integer n and the exact remainder h3 (|h3| <= 1/2)
    ///   l1 + l2 + e1 + p2             below 2^-43: the rounding errors of those two sums and two small terms
    ///   e2 + p3                       below 2^-97
    ///
    /// f = h3 + (all the small terms) is the fraction of x 2/pi, summed with TwoSum and so with an error near 2^-106 of
    /// the largest small term, not of 1: even if h3 and the small terms cancel to 2^-62 the sum keeps 2^-62 2^-53 of
    /// precision. r = f pi/2 as a double-double product.
    template<ArithBackend B>
    VX_INLINE void rempi(B b, typename B::val x, typename B::val& n, typename B::val& rh, typename B::val& rl) {
        namespace R = poly::rempi;
        using val = typename B::val;
        val m, e;
        b.frexp_parts(x, m, e);
        const auto j  = b.floor(b.mul(b.sub(e, b.k(49.0)), b.k(0.125)));     // row; e - 49 in 0..975
        const auto mp = b.mul(x, b.pow2(b.fma(b.k(-8.0), j, b.k(4.0))));       // M' = x 2^(4 - 8j), an integer
        const auto row = b.mul(j, b.k(4.0));
        const auto r0 = b.lookup(R::table + 0, row), r1 = b.lookup(R::table + 1, row);
        const auto r2 = b.lookup(R::table + 2, row), r3 = b.lookup(R::table + 3, row);
        const auto p0 = b.mul(mp, r0), e0 = b.fma(mp, r0, b.neg(p0));
        const auto p1 = b.mul(mp, r1), e1 = b.fma(mp, r1, b.neg(p1));
        const auto p2 = b.mul(mp, r2), e2 = b.fma(mp, r2, b.neg(p2));
        const auto p3 = b.mul(mp, r3);
        // p0 mod 4: exact (p0 is a multiple of 8 above 2^55, so the result is 0 there).
        const auto y0 = b.sub(p0, b.mul(b.k(4.0), b.floor(b.mul(p0, b.k(0.25)))));
        val h1, l1, h2, l2;
        two_sum<B>(b, y0, e0, h1, l1);
        two_sum<B>(b, h1, p1, h2, l2);
        n = b.round_nearest(h2);
        val s = b.sub(h2, n), c1, c2, c3, c4;
        two_sum<B>(b, s, l1, s, c1);
        two_sum<B>(b, s, l2, s, c2);
        two_sum<B>(b, s, e1, s, c3);
        two_sum<B>(b, s, p2, s, c4);
        const auto c = b.add(b.add(b.add(c1, c2), b.add(c3, c4)), b.add(e2, p3));
        val fh, fl;
        two_sum<B>(b, s, c, fh, fl);
        // r = f pi/2 with f = fh + fl and pi/2 = hi + lo.
        rh = b.mul(fh, b.k(R::pio2_hi));
        rl = b.fma(fh, b.k(R::pio2_hi), b.neg(rh));
        rl = b.fma(fh, b.k(R::pio2_lo), rl);
        rl = b.fma(fl, b.k(R::pio2_hi), rl);
    }

    /// d - q pi with pi = A + B + C, for the integer-valued `q` of `pi_mult` times pi (`scale` = 1/2 for q pi/2, a
    /// power of two: the products stay exact). The first `fma` is exact: A has three zero low bits, q A is a multiple
    /// of 2^-49 and x of the fast arm is a multiple of 2^-48 or finer where it matters (|d| < 2 below), so the
    /// difference has at most 52 significant bits. The second and third add the rest of pi to 2^-160: the result is d
    /// to half an ULP even where it is 2^-60 (the doubles next to a multiple of pi).
    template<ArithBackend B>
    VX_INLINE typename B::val reduce_pi(B b, typename B::val x, typename B::val q, double scale) {
        namespace T = poly::trigfast;
        auto d = b.fma(q, b.k(-T::pi_a * scale), x);
        d      = b.fma(q, b.k(-T::pi_b * scale), d);
        return b.fma(q, b.k(-T::pi_c * scale), d);
    }

    /// The reduction of `sincos_core` and of the slow arm of `tan`: q = round(x*2/pi) and r = x - q*pi/2 with |r| <=
    /// pi/4 (1 + 2^-40), `r + rl` to the digits Payne-Hanek keeps. Up to |x| = 2^48 a Cody-Waite reduction with pi/2 in
    /// three parts and q from a double-double product; above it, up to DBL_MAX, `rempi` (Payne-Hanek). Both leave the
    /// remainder as `r` and a second word `rl` that corrects the functions of `r` to first order. Both reductions are
    /// selected per lane; Payne-Hanek runs only when some lane needs it. +-inf becomes NaN (so do NaN `q` and `r`).
    template<ArithBackend B>
    VX_INLINE void trig_reduce(B b, typename B::val x0, typename B::val& q, typename B::val& r, typename B::val& rl) {
        // +-inf becomes NaN here; a NaN stays one.
        const auto x = b.select_lt(b.k(std::numeric_limits<double>::max()), b.abs(x0),
                                   b.k(std::numeric_limits<double>::quiet_NaN()), x0);
        const auto ax = b.abs(x);
        const auto huge = b.k(k_trig_reduction_limit);
        // q = round(x 2/pi) with x 2/pi as a double-double product: a rounded x 2/pi has an error of 2^-53 of itself, which
        // makes q one too large or too small near the halves once x is beyond 2^40, and r then leaves [-pi/4, pi/4]
        // by enough to lose the digits of the functions of r (tan's rational function above all).
        const auto p_cw = b.mul(x, b.k(poly::trigfast::two_over_pi));
        const auto e_cw = b.fma(x, b.k(poly::trigfast::two_over_pi), b.neg(p_cw));          // the rounding error of p_cw
        const auto n_cw = b.round_nearest(p_cw);
        const auto f_cw = b.add(b.sub(p_cw, n_cw), b.fma(x, b.k(poly::trigfast::two_over_pi_lo), e_cw));
        const auto q_cw = b.add(n_cw, b.round_nearest(f_cw));
        // r = x - q pi/2 with pi/2 = a + b + c in three doubles (`reduce_pi`), as r + rl with one rounding in the pair
        // instead of two: x - q a is exact; q b is the exact pair p + pe; (x - q a) - p is the exact pair hi + e2
        // (TwoSum); the small terms e2 - pe - q c add to it in double-double. r + rl is then right to about 2^-100 of
        // |r| + 2^-110, where three `fma`s leave half an ULP of r (and a second one once q c is above a quarter of it).
        const double ha = 0.5 * poly::trigfast::pi_a, hb = 0.5 * poly::trigfast::pi_b, hc = 0.5 * poly::trigfast::pi_c;
        const auto d1 = b.fma(q_cw, b.k(-ha), x);
        const auto pb = b.mul(q_cw, b.k(hb));
        const auto pe = b.fma(q_cw, b.k(hb), b.neg(pb));
        typename B::val hi, e2;
        two_sum<B>(b, d1, b.neg(pb), hi, e2);
        const auto corr = b.fma(q_cw, b.k(-hc), b.sub(e2, pe));
        typename B::val r_cw, rl_cw;
        two_sum<B>(b, hi, corr, r_cw, rl_cw);
        q = q_cw;
        r = r_cw;
        rl = rl_cw;
        // Payne-Hanek, on |x| where |x| > 2^48 and on a harmless 2^60 elsewhere (a NaN compares false: 2^60). It costs
        // three times the rest of the function, so it is skipped when no lane needs it: the lanes take the Cody-Waite
        // values either way, so the skip changes no result, only the time.
        if (b.any_lt(huge, ax)) {
            typename B::val n_ph, rh_ph, rl_ph;
            rempi<B>(b, b.select_lt(huge, ax, ax, b.k(0x1p60)), n_ph, rh_ph, rl_ph);
            const auto sgn = b.copysign(b.k(1.0), x);                   // x = -|x|: n and r change sign
            q  = b.select_lt(huge, ax, b.mul(n_ph, sgn), q_cw);
            r  = b.select_lt(huge, ax, b.mul(rh_ph, sgn), r_cw);
            rl = b.select_lt(huge, ax, b.mul(rl_ph, sgn), rl_cw);
        }
    }

    /// sin & cos together: q = round(x*2/pi); r = x - q*pi/2, from `trig_reduce`. NaN for NaN and for +-inf.
    template<ArithBackend B>
    VX_INLINE void sincos_core(B b, typename B::val x0, typename B::val& s, typename B::val& c) {
        namespace T = poly::trig_;
        typename B::val q, r, rl;
        trig_reduce<B>(b, x0, q, r, rl);
        const auto z = b.mul(r, r);
        auto sp = b.k(T::S0);
        sp=b.fma(sp,z,b.k(T::S1)); sp=b.fma(sp,z,b.k(T::S2)); sp=b.fma(sp,z,b.k(T::S3));
        sp=b.fma(sp,z,b.k(T::S4)); sp=b.fma(sp,z,b.k(T::S5));
        const auto sin0 = b.fma(b.mul(r, z), sp, r);                 // r + r*z*S(z)
        auto cp = b.k(T::C0);
        cp=b.fma(cp,z,b.k(T::C1)); cp=b.fma(cp,z,b.k(T::C2)); cp=b.fma(cp,z,b.k(T::C3));
        cp=b.fma(cp,z,b.k(T::C4)); cp=b.fma(cp,z,b.k(T::C5));
        const auto cos0 = b.fma(b.mul(z, z), cp, b.sub(b.k(1.0), b.mul(b.k(0.5), z))); // 1 - z/2 + z^2 C
        // The second word of r; for Cody-Waite rl = 0 and both are exactly sin0 and cos0.
        const auto sinp = b.fma(rl, cos0, sin0);
        const auto cosp = b.fma(b.neg(rl), sin0, cos0);
        const auto qm4 = b.sub(q, b.mul(b.k(4.0), b.floor(b.mul(q, b.k(0.25))))); // q mod 4
        const auto par = b.sub(qm4, b.mul(b.k(2.0), b.floor(b.mul(qm4, b.k(0.5))))); // 0 or 1
        const auto poly_s = b.select_lt(par, b.k(0.5), sinp, cosp);   // even:sin odd:cos
        const auto sign_s = b.select_lt(qm4, b.k(2.0), b.k(1.0), b.k(-1.0)); // {2,3}->-1
        s = b.mul(sign_s, poly_s);
        const auto poly_c = b.select_lt(par, b.k(0.5), cosp, sinp);   // even:cos odd:sin
        const auto sign_c = b.select_lt(qm4, b.k(1.0), b.k(1.0), b.select_lt(qm4, b.k(3.0), b.k(-1.0), b.k(1.0)));
        c = b.mul(sign_c, poly_c);
    }

    /// `reduce_pi` on the rows RA, RA + 1, RA + 2 of `trig_pool` (-pi or -pi/2 in three parts), and in `s` the square of the
    /// argument after the first two: the third part is below 2^-106 q and changes d^2 by at most 2^-52 of itself where
    /// it matters (d >= 2^-27; below that d^2 U(d^2) is negligible whatever d^2 is), so the square does not wait for the
    /// third `fma`: a shorter chain, which the loop of a throughput-bound caller feels.
    template<std::size_t RA, ArithBackend B, class P>
    VX_INLINE typename B::val reduce_pi_k(B b, const P& kp, typename B::val x, typename B::val q, typename B::val& s) {
        auto d = b.fma(q, kp(RA), x);
        d      = b.fma(q, kp(RA + 1), d);
        s      = b.mul(d, d);
        return b.fma(q, kp(RA + 2), d);
    }

    // sin, cos and tan: a short fast arm for |x| < 2^24 and `sincos_core` (Cody-Waite to 2^48, Payne-Hanek above) for the
    // lanes beyond, behind `any_lt`. The fast arm is SLEEF's u35 design (src/libm/sleefsimddp.c, Boost Software
    // License) rebuilt on exact reductions: x is reduced modulo pi (sin), modulo pi with a half turn added (cos) or
    // modulo pi/2 (tan) by `fma`s with pi in three parts (trig_fast_coeffs.hpp), and the polynomial runs on |d| <= pi/2
    // (pi/4 for tan), as independent pairs (`horner_pairs`). No table. The constants are rows of `trig_pool` (memory
    // operands on AVX2), and the guard on |x| is the first thing a call does: the lanes beyond 2^24 go to a cold function.

    /// Row numbers of `trig_pool`, the constants of the fast arms of sin, cos and tan: 1/pi, 2/pi, the rounding shift, 1/2,
    /// 2, -1, 1, the limit of the fast arm; then -pi (A, B, C) and -pi/2 (A, B, C) in three consecutive rows each, the
    /// polynomials `sin_u` (8), `tan_n` (4) and `tan_d` (3); then, for the rounding toward zero of `cos_fast` on AVX-512,
    /// -1/pi, 2^52, 2^52 - 1/2 and +pi (A, B, C).
    namespace trig_k {
        inline constexpr std::size_t inv_pi = 0, two_over_pi = 1, shift = 2, half = 3, two = 4, minus_one = 5, one = 6,
                                     limit = 7, pi = 8, pi_half = 11, sin_u = 14, tan_n = 22, tan_d = 26, neg_inv_pi = 29, two52 = 30, half_off = 31,
                                     pi_pos = 32, count = 35;
    }
    inline constexpr auto trig_pool = [] {
        namespace T = poly::trigfast;
        double a[trig_k::count] = {};
        a[trig_k::inv_pi]      = T::inv_pi;
        a[trig_k::two_over_pi] = T::two_over_pi;
        a[trig_k::shift]       = 0x1.8p52;
        a[trig_k::half]        = 0.5;
        a[trig_k::two]         = 2.0;
        a[trig_k::minus_one]   = -1.0;
        a[trig_k::one]         = 1.0;
        a[trig_k::limit]       = 0x1p24;
        a[trig_k::pi]          = -T::pi_a;
        a[trig_k::pi + 1]      = -T::pi_b;
        a[trig_k::pi + 2]      = -T::pi_c;
        a[trig_k::pi_half]     = -T::pi_a * 0.5;
        a[trig_k::pi_half + 1] = -T::pi_b * 0.5;
        a[trig_k::pi_half + 2] = -T::pi_c * 0.5;
        for (std::size_t i = 0; i < 8; ++i) a[trig_k::sin_u + i] = T::sin_u[i];
        for (std::size_t i = 0; i < 4; ++i) a[trig_k::tan_n + i] = T::tan_n[i];
        for (std::size_t i = 0; i < 3; ++i) a[trig_k::tan_d + i] = T::tan_d[i];
        a[trig_k::neg_inv_pi]  = -T::inv_pi;
        a[trig_k::two52]       = 0x1p52;
        a[trig_k::half_off]    = 0x1p52 - 0.5;
        a[trig_k::pi_pos]      = T::pi_a;
        a[trig_k::pi_pos + 1]  = T::pi_b;
        a[trig_k::pi_pos + 2]  = T::pi_c;
        return ConstPool<trig_k::count>(a);
    }();

    /// |x| below which sin, cos and tan take the fast arm. The quotient x / pi is rounded to 2^-53 of itself, so q is
    /// off by one only when x / pi is within 2^-53 |x / pi| of a half integer, and then d is still within the margin of
    /// the polynomials (2^-20 of the interval); the limit keeps that true with room, and keeps the integer q below
    /// 2^24.
    inline constexpr double k_trig_fast_limit = 0x1p24;

    /// `r` with its sign flipped in the lanes where the lowest bit of the integer in `u` is set (the bits of the `z` of
    /// the reductions below): adding the bit to the sign bit is an exclusive or there, a NaN stays one.
    template<ArithBackend B>
    VX_INLINE typename B::val flip_by_parity(B b, typename B::val r, typename B::bits u) {
        return b.from_bits(b.iadd(b.to_bits(r), b.ishl(u, 63)));
    }

    /// sin d for |d| <= pi/2 (1 + 2^-20): d (1 + s U(s)), s = d^2 (the caller's square, see `reduce_pi_k`), U of degree 7
    /// (trig_fast_coeffs.hpp, 0.02 x 2^-53 relative to the result; the coefficients are chosen so that sin_poly(fl(pi/2))
    /// is exactly 1, which makes cos(0) exactly 1). The product form keeps the sign of a zero d, which d + d s U(s) would
    /// lose.
    ///
    /// The polynomial runs in pairs of coefficients (`Pairs`, `horner_pairs_k`: a chain of fmas half as long, one product
    /// more) or by Horner's rule; both give 0.02 x 2^-53 of polynomial error and the same value at fl(pi/2) (cos(0) = 1),
    /// and differ in the last bits of the sum. CI (2026-12-18, vxcore-bench, 20 jobs): Horner for sin on AVX-512 took Intel
    /// from -1 to +16 and Zen 4/5 from +3 to +17 (20 operations against 21; ULP 2.07 against 2.44), and was neutral to
    /// +3 at AVX2 (sin Intel +10 -> +13, Zen 4/5 +14 -> +14, cos Intel +5 -> +8). So sin and the AVX2 cos use Horner; the
    /// AVX-512 cos keeps pairs (its `fma_rz` arm was tuned with them).
    template<bool Pairs, ArithBackend B, class P>
    VX_INLINE typename B::val sin_poly(B b, const P& kp, typename B::val d, typename B::val s) {
        namespace K = trig_k;
        typename B::val u;
        if constexpr (Pairs)
            u = horner_pairs_k<K::sin_u, 8>(b, kp, s, b.mul(s, s));
        else
            u = horner_k<K::sin_u, 8>(b, kp, s);
        return b.mul(d, b.fma(s, u, kp(K::one)));
    }

    /// The fast arm of `sin_core`: right for |x| < `k_trig_fast_limit` in every lane, meaningless beyond.
    template<ArithBackend B>
    VX_INLINE typename B::val sin_fast(B b, typename B::val x) {
        namespace K = trig_k;
        const auto kp    = b.pool(trig_pool);
        const auto shift = kp(K::shift);
        const auto z     = b.fma(x, kp(K::inv_pi), shift);
        const auto q     = b.sub(z, shift);
        typename B::val s;
        const auto d = flip_by_parity<B>(b, reduce_pi_k<K::pi>(b, kp, x, q, s), b.to_bits(z));   // (-1)^q d: the sign applies to d, not to the product
        return sin_poly<false>(b, kp, d, s);
    }
    /// sin of a vector with a lane at or beyond `k_trig_fast_limit`, out of line (and cold) so that the loop of a caller holds
    /// the fast arm alone: with the arm for the large arguments inline, GCC keeps the constants and the copies of x of both
    /// arms alive across the loop and repeats broadcasts in it. The lanes below the limit take the second copy of the fast
    /// arm.
    template<ArithBackend B>
    [[gnu::noinline, gnu::cold]] typename B::val sin_wide(B b, typename B::val x, typename B::val ax) {
        typename B::val sn, c;
        sincos_core<B>(b, x, sn, c);
        return b.select_lt(b.k(k_trig_fast_limit), ax, sn, sin_fast<B>(b, x));
    }

    /// sin(x), max error 2.4 ULP (measured; 1.6 from 2^24 on), sin(+-0) = +-0 and sin(NaN or +-inf) = NaN.
    ///
    /// Fast arm: q = round(x / pi) from adding 1.5 2^52 (the parity of q is in the low bit of the sum), d = x - q pi,
    /// sin x = (-1)^q sin d.
    template<ArithBackend B>
    VX_INLINE typename B::val sin_core(B b, typename B::val x) {
        const auto ax = b.abs(x);
        if (b.any_lt(b.k(k_trig_fast_limit), ax)) [[unlikely]]
            return sin_wide<B>(b, x, ax);
        return sin_fast<B>(b, x);
    }

    /// The fast arm of `cos_core`, as `sin_fast`.
    ///
    /// On AVX-512 (`B::zmm`) the half turn comes from rounding toward zero, as SVML's cosine does: with t = -|x|, the
    /// product t (-1/pi) + 2^52 rounded toward zero is z = 2^52 + k, k = floor(|x| / pi) (|x| / pi >= 0 is below 2^52 here,
    /// where an ulp of the sum is 1), so m = z - (2^52 - 1/2) = k + 1/2 is the half-integer multiple of pi with the
    /// remainder e = m pi - |x| in (-pi/2, pi/2] (the sign of d below): two operations for the m that
    /// the general arm gets in four (the sum with 1/2, the rounding constant, its removal and 2m - 1), and the parity of k
    /// is the low bit of z. cos x = cos |x| = (-1)^(k+1) sin(|x| - m pi) = (-1)^k sin(e), so the flip by the parity of z
    /// applies to e and the polynomial is the same. The reduction runs on the products m pi_a, m pi_b, m pi_c of the
    /// same odd multiples of pi/2 as the general arm's (2m times pi/2), so e is the d of the general arm, negated, except
    /// where |x| / pi is an integer to the last bit (a tie that rounds to even there and down here): both are then within
    /// the polynomial's interval.
    template<ArithBackend B>
    VX_INLINE typename B::val cos_fast(B b, typename B::val x) {
        namespace K = trig_k;
        const auto kp = b.pool(trig_pool);
        typename B::val s;
        if constexpr (B::zmm) {
            const auto nax = b.nabs(x);
            const auto z   = b.fma_rz(nax, kp(K::neg_inv_pi), kp(K::two52));
            const auto m   = b.sub(z, kp(K::half_off));
            const auto e   = flip_by_parity<B>(b, reduce_pi_k<K::pi_pos>(b, kp, nax, m, s), b.to_bits(z));
            return sin_poly<true>(b, kp, e, s);
        } else {
            const auto shift = kp(K::shift);
            const auto z = b.add(b.fma(x, kp(K::inv_pi), kp(K::half)), shift);
            const auto m = b.sub(z, shift);
            const auto q = b.fma(m, kp(K::two), kp(K::minus_one));          // 2m - 1: an odd number of half turns
            const auto d = flip_by_parity<B>(b, reduce_pi_k<K::pi_half>(b, kp, x, q, s), b.to_bits(z));
            return sin_poly<false>(b, kp, d, s);
        }
    }
    /// `sin_wide` for the cosine.
    template<ArithBackend B>
    [[gnu::noinline, gnu::cold]] typename B::val cos_wide(B b, typename B::val x, typename B::val ax) {
        typename B::val sn, c;
        sincos_core<B>(b, x, sn, c);
        return b.select_lt(b.k(k_trig_fast_limit), ax, c, cos_fast<B>(b, x));
    }

    /// cos(x), max error 2.5 ULP (measured, 2.6 for |x| < 1e-4; 1.6 from 2^24 on), cos(x) = 1 for |x| <= 2^-53 (+-0
    /// included: the polynomial is exactly 1 at the argument fl(pi/2) it gets there) and within an ULP of 1 up to
    /// 2^-26, cos(NaN or +-inf) = NaN.
    ///
    /// Fast arm: cos x = sin(x + pi/2) = (-1)^m sin(e) with m = round(x / pi + 1/2) and e = x - (2m - 1) pi/2, so that
    /// the argument of the polynomial is small where cos is (no cancellation near the zeros of the cosine).
    template<ArithBackend B>
    VX_INLINE typename B::val cos_core(B b, typename B::val x) {
        if constexpr (B::zmm) {
            // -|x| is the one operation that `cos_fast` takes on x: the guard looks at it, below -2^24.
            if (b.any_lt(b.nabs(x), b.k(-k_trig_fast_limit))) [[unlikely]]
                return cos_wide<B>(b, x, b.abs(x));
        } else {
            const auto ax = b.abs(x);
            if (b.any_lt(b.k(k_trig_fast_limit), ax)) [[unlikely]]
                return cos_wide<B>(b, x, ax);
        }
        return cos_fast<B>(b, x);
    }

    /// The two operands of the quotient tan d = d N(s) / D(s) (s = d^2, |d| <= pi/4 (1 + 2^-20), N = 1 + s Nn(s) with
    /// Nn of degree 3 and D = 1 + s^2 Dn(s) with Dn of degree 2: trig_fast_coeffs.hpp) that give tan q pi/2 + d: for an
    /// even q, d N over D; for an odd q the tangent is minus the cotangent, so the same two numbers the other way round
    /// (the minus sign is the caller's). `odd` has its sign bit set in the lanes of an odd q (`swap_sign` reads it;
    /// the other bits do not matter).
    ///
    /// The shape of the two keeps the rounding errors small: d N is d + d s Nn, one rounding of a sum that is mostly d,
    /// and D has no term in s, so it stays within 7 percent of 1 (a rational function with a term in s is down to 0.72
    /// at d = pi/4, and its rounding errors are 0.4 ULP larger). d N keeps the sign of d, a zero d included, with no
    /// operation for it: the constant term of Nn is positive, so for d = -0 the product d s Nn is -0, and -0 + -0 is -0
    /// (a negative constant term would give +0 there, and `copysign` would be needed: the static_assert guards it).
    /// Where d is not zero the sum has its sign too: N is between 1 and 1.2 on the whole interval.
    template<ArithBackend B, class P>
    VX_INLINE void tan_operands(B b, const P& kp, typename B::val d, typename B::val s, typename B::bits odd,
                                typename B::val& top, typename B::val& bot) {
        namespace K = trig_k;
        static_assert(poly::trigfast::tan_n[3] > 0.0, "the sign of a zero d needs a positive constant term of Nn");
        const auto num = b.fma(b.mul(d, s), horner_k<K::tan_n, 4>(b, kp, s), d);
        const auto den = b.fma(b.mul(s, s), horner_k<K::tan_d, 3>(b, kp, s), kp(K::one));
        b.swap_sign(odd, num, den, top, bot);   // an odd q: den over num
    }

    /// tan of the lanes of `sincos_core`'s range that the fast arm does not take (|x| >= 2^24, up to DBL_MAX; NaN for
    /// +-inf and NaN): the same quotient on the reduced argument r, and the second word of the reduction in first
    /// order, tan(r + rl) = tan r + rl (1 + tan^2 r) and cot(r + rl) = cot r - rl (1 + cot^2 r), which keeps the digits
    /// where r is as small as 2^-61.
    template<ArithBackend B>
    VX_INLINE typename B::val tan_slow(B b, typename B::val x) {
        typename B::val q, r, rl;
        trig_reduce<B>(b, x, q, r, rl);
        const auto par = b.sub(q, b.mul(b.k(2.0), b.floor(b.mul(q, b.k(0.5)))));   // 1 for an odd q, else 0
        typename B::val top, bot;
        tan_operands<B>(b, b.pool(trig_pool), r, b.mul(r, r),
                        b.select_bits_lt(b.k(0.5), par, kbits<0x8000000000000000ULL>(b), kbits<0>(b)), top, bot);
        const auto sgn = b.select_lt(par, b.k(0.5), b.k(1.0), b.k(-1.0));          // tan = -cot for an odd q
        const auto w = b.div(top, bot);
        return b.mul(sgn, b.fma(b.mul(rl, sgn), b.fma(w, w, b.k(1.0)), w));
    }

    /// The fast arm of `tan_core`, as `sin_fast`.
    template<ArithBackend B>
    VX_INLINE typename B::val tan_fast(B b, typename B::val x) {
        namespace K = trig_k;
        const auto kp    = b.pool(trig_pool);
        const auto shift = kp(K::shift);
        const auto z = b.fma(x, kp(K::two_over_pi), shift);
        const auto q = b.sub(z, shift);
        typename B::val s;
        const auto d = reduce_pi_k<K::pi_half>(b, kp, x, q, s);
        const auto u = b.to_bits(z);
        typename B::val top, bot;
        tan_operands<B>(b, kp, d, s, b.ishl(u, 63), top, bot);          // the sign bit is the parity of q
        return flip_by_parity<B>(b, b.div(top, bot), u);
    }
    /// `sin_wide` for the tangent.
    template<ArithBackend B>
    [[gnu::noinline, gnu::cold]] typename B::val tan_wide(B b, typename B::val x, typename B::val ax) {
        return b.select_lt(b.k(k_trig_fast_limit), ax, tan_slow<B>(b, x), tan_fast<B>(b, x));
    }

    /// tan(x), max error 2.9 ULP (measured; 2.4 from 2^24 on), tan(+-0) = +-0 and tan(NaN or +-inf) = NaN.
    ///
    /// Fast arm: q = round(2x / pi), d = x - q pi/2 (|d| <= pi/4), then `tan_operands` and one division, with the sign
    /// of the cotangent from the parity of q.
    template<ArithBackend B>
    VX_INLINE typename B::val tan_core(B b, typename B::val x) {
        const auto ax = b.abs(x);
        if (b.any_lt(b.k(k_trig_fast_limit), ax)) [[unlikely]]
            return tan_wide<B>(b, x, ax);
        return tan_fast<B>(b, x);
    }

    /// atan(x), max error 2.6 ULP (at the low end of the middle range, |x| in [tan(pi/8), 1/2]; under 1.3 above 1 and
    /// under 0.9 below tan(pi/8)), NaN gives NaN, atan(+-inf) is +-pi/2 and atan(+-0) is +-0. The error is that of the
    /// quotient u, rounded twice (the denominator and the division), and of pi/4 as one double.
    ///
    /// One division reduces |x| to u in [-tan(pi/8), tan(pi/8)] and an angle B, atan|x| = B + atan(u):
    ///     |x| <= tan(pi/8)                u = |x|,              B = 0
    ///     tan(pi/8) < |x| <= tan(3pi/8)   u = (|x| - 1)/(|x| + 1),  B = pi/4
    ///     |x| > tan(3pi/8)                u = -1/|x|,           B = pi/2
    /// as one quotient (alpha |x| - gamma) / (gamma |x| + alpha) whose coefficients alpha and gamma are 0 or 1 (a
    /// select each, no branch), then atan(u) = u + u^3 P(u^2) with P of degree 9 (poly::atan_, Remez, 0.32 of 2^-53),
    /// evaluated in pairs of coefficients.
    /// Cephes' rational with two range folds, which this replaces, took three divisions. The ranges (and the clamp of
    /// |x| to DBL_MAX, which keeps alpha |x| finite for infinity) are why |x| = inf gives pi/2 with no case of its own.
    template<ArithBackend B>
    VX_INLINE typename B::val atan_core(B b, typename B::val x) {
        namespace A = poly::atan_;
        const auto one = b.k(1.0);
        const auto absx = b.abs(x);
        if constexpr (B::zmm) {
            // The three cases written as selects of the operands themselves, each of which is one masked operation at AVX-512
            // (`vsubpd {k}`, `vaddpd {k}`, `vmovapd {k}`): no flags alpha and gamma, no product by them, no clamp of |x|
            // (an infinity gives the quotient -1 / inf = -0 in the last case), no sum for the angle (a masked add of pi/4 or
            // pi/2 to atan(u)). The same values as the general form below.
            const auto num = b.select_lt(b.k(A::tan3pi8), absx, b.k(-1.0),
                                         b.select_lt(b.k(A::tanpi8), absx, b.sub(absx, one), absx));
            const auto den = b.select_lt(b.k(A::tan3pi8), absx, absx,
                                         b.select_lt(b.k(A::tanpi8), absx, b.add(absx, one), one));
            const auto u = b.div(num, den);
            const auto z = b.mul(u, u);
            const auto p = horner_pairs<B>(b, z, b.mul(z, z), A::P);
            const auto t = b.fma(b.mul(u, z), p, u);
            const auto s = b.select_lt(b.k(A::tan3pi8), absx, b.add(t, b.k(2.0 * A::pi4_hi)),
                                       b.select_lt(b.k(A::tanpi8), absx, b.add(t, b.k(A::pi4_hi)), t));
            return b.copysign(s, x);
        }
        // NaN stays NaN (min takes its second operand); an infinity becomes DBL_MAX. The two tests read |x|, which
        // gives the same answer as the clamped value and is ready sooner.
        const auto ax  = b.min(b.k(std::numeric_limits<double>::max()), absx);
        const auto gamma = b.select_lt(b.k(A::tanpi8), absx, one, b.k(0.0));
        const auto alpha = b.select_lt(b.k(A::tan3pi8), absx, b.k(0.0), one);
        const auto u = b.div(b.fma(ax, alpha, b.neg(gamma)), b.fma(ax, gamma, alpha));
        const auto z = b.mul(u, u);
        // P by pairs of coefficients (`horner_pairs`): five fmas in the chain after the division instead of nine, which
        // a Cascade Lake Xeon feels at both widths (the scheduler cannot overlap a chain this long with the next
        // vector's; 8% at AVX-512, 14% at AVX2), for the same number of fmas.
        const auto p = horner_pairs<B>(b, z, b.mul(z, z), A::P);
        const auto t = b.fma(b.mul(u, z), p, u);                       // atan(u)
        const auto base = b.fma(b.sub(gamma, alpha), b.k(A::pi4_hi), b.k(A::pi4_hi));   // 0, pi/4 or pi/2, exactly
        return b.copysign(b.add(t, base), x);
    }
    /// Whether the AVX-512 asin and acos take their square root from `vrsqrt14pd` (`neg2_sqrt`) or from `vsqrtpd`. The
    /// owner has left it at `vsqrtpd` for now: CI (2026-12-18, vxcore-bench, 20 jobs, median margin against the faster of
    /// SVML and libmvec) shows a trade between vendors, not a win.
    ///
    ///                    vsqrtpd (false)   rsqrt14 (true)
    ///     asin  Intel         -1               +22 (+25 with the polynomial in pairs, as it is here)
    ///     asin  Zen 4/5      +16 (+18)         -9 (-8)
    ///     acos  Intel         +1               +20
    ///     acos  Zen 4/5      +11 (+12)         -8
    ///
    /// Granite and Emerald Rapids are bound by the 18 cycles the divider takes for eight lanes (as much per element at
    /// four), the Zen cores by their fma ports, which the five more operations load. One line each flips them: the polynomial
    /// of asin is evaluated in pairs either way (with the root from `vrsqrt14pd` the pairs were 3 points better on Intel).
    inline constexpr bool k_asin_rsqrt14 = false, k_acos_rsqrt14 = false;

    /// `-2 sqrt(t)` for t in [0, 1/2] (NaN for a negative or NaN t), to within 0.6 ULP of the square root (correct rounding
    /// is 0.5).
    ///
    /// With `Rsqrt` on AVX-512 (`B::zmm`) it is not `vsqrtpd`, which keeps the divider busy for 18 cycles a vector on Granite
    /// Rapids (16 on Zen 4, 8 on Zen 5) while the fma ports idle, and which every library's asin and acos is bound by. It is
    /// `vrsqrt14pd` and a Goldschmidt iteration with a last correction from the residual, nine operations on the fma
    /// ports (see `k_asin_rsqrt14` for what CI measured). With r = 1/sqrt(t) (1 + rho), |rho| <= 2^-14: a = t r = sqrt(t) (1 + rho) and h = r/2 = 1/(2 sqrt t) (1 + rho);
    /// d = 1/2 - a h is rho/2 (1 + ...); a1 = a (1 + d) and h1 = h (1 + d) are good to 1.5 rho^2 = 2^-27.4, the residual
    /// e = t - a1^2 is exact to its rounding (`fnma` takes the whole product), and a2 = a1 + e h1 has the error 1.5 rho^2
    /// times that of h1, 2^-55, and one rounding. t = 0 (x = +-1) would give r = inf and a = NaN: r is clamped to 2^500,
    /// which gives 0 all the way through (a h = 0, d = 1/2, e = 0). The other widths keep `sqrt` (four lanes of it cost the
    /// divider 9 cycles on Granite Rapids, as much per lane as eight do).
    template<bool Rsqrt, ArithBackend B>
    VX_INLINE typename B::val neg2_sqrt(B b, typename B::val t) {
        if constexpr (B::zmm && Rsqrt) {
            const auto r  = b.min(b.k(0x1p500), b.rsqrt14(t));      // a NaN (t < 0) stays one: min takes its second operand
            const auto a  = b.mul(t, r);
            const auto h  = b.mul(b.k(0.5), r);
            const auto d  = b.fnma(a, h, b.k(0.5));
            const auto a1 = b.fma(a, d, a);
            const auto h1 = b.fma(h, d, h);
            const auto e  = b.fnma(a1, a1, t);
            return b.mul(b.k(-2.0), b.fma(e, h1, a1));
        } else {
            return b.mul(b.k(-2.0), b.sqrt(t));
        }
    }

    /// The two halves of asin and acos for |x| <= 1, with z in [0, 1/4] for both (poly::asin_, a degree-11 Remez fit
    /// of asin(s) = s + s z P(z)):
    ///     |x| <  1/2   z = x^2,           y0 = |x|                 asin|x| = y0 + y0 z P(z)
    ///     |x| >= 1/2   z = (1 - |x|)/2,   y0 = -2 sqrt(z) = `yu`   asin|x| = pi/2 + y0 + y0 z P(z)
    /// `z` comes from one `min`: x^2 < 1/4 <= (1 - |x|)/2 below 1/2, the other way above (the doubles around 1/2
    /// included), so there is no select for it; 1 - |x| is exact above 1/2. `zp` = z P(z), and `yu` is the y0 of the upper
    /// half in every lane (the caller selects). Outside [-1, 1] and for NaN the square root of z < 0 or NaN makes `yu` a
    /// NaN, so no case is needed for them.
    ///
    /// The polynomial is evaluated in pairs of coefficients (`Pairs`: asin) or by Horner's rule (acos). Pairs halve the
    /// chain of fmas and cost a product, a broadcast of a constant and a register copy more; asin gained 5% from it on
    /// Intel and AMD servers, acos, whose epilogue is longer and whose 16 ymm registers are fewer, lost: its loop
    /// at AVX2 had the extra broadcasts and copies and 51 instructions where Horner's has 46.
    template<bool Pairs, bool Rsqrt, ArithBackend B>
    VX_INLINE void asin_parts(B b, typename B::val ax, typename B::val& yu, typename B::val& zp) {
        namespace A = poly::asin_;
        const auto t = b.fma(b.k(-0.5), ax, b.k(0.5));                // (1 - |x|) / 2
        const auto z = b.min(b.mul(ax, ax), t);
        // Horner's rule as a plain loop, not `horner()`: in the benchmark's loop GCC 14 compiles acos 17% slower at AVX2
        // through the helper's fold expression (0.82 against 0.70 ns on Raptor Lake, the same on the CI servers).
        auto p = b.k(A::P[0]);
        if constexpr (Pairs)
            p = horner_pairs<B>(b, z, b.mul(z, z), A::P);
        else
            for (std::size_t i = 1; i < std::size(A::P); ++i) p = b.fma(p, z, b.k(A::P[i]));
        zp = b.mul(z, p);
        yu = neg2_sqrt<Rsqrt, B>(b, t);
    }

    /// asin(x), max error 2.5 ULP (|x| in [0.75, 1], where pi/2 as one double, the square root and the sum before the
    /// last fma each add to it; under 0.7 below 1/4) (poly::asin_). Exactly odd; asin(+-0) = +-0, asin(+-1) = +-pi/2,
    /// NaN outside [-1, 1]. In the upper half the sum pi/2 + y0 comes first: it is exact where it cancels (|y0| >=
    /// pi/4, next to |x| = 1/2, by Sterbenz's lemma), and y0 z P(z), the small term, is the last fma: one rounding.
    /// The design of SVML's and ARM's asin (optimized-routines advsimd/asin.c, MIT): one polynomial for both
    /// halves, a single square root, no division.
    template<ArithBackend B>
    VX_INLINE typename B::val asin_core(B b, typename B::val x) {
        namespace A = poly::asin_;
        const auto ax = b.abs(x);
        const auto half = b.k(0.5);
        typename B::val yu, zp;
        asin_parts<true, k_asin_rsqrt14, B>(b, ax, yu, zp);
        if constexpr (B::zmm) {
            // The sum is selected whole (one masked vaddpd where `y0 + base` took a blend and an add).
            const auto y0 = b.select_lt(half, ax, yu, ax);
            const auto s  = b.select_lt(half, ax, b.add(yu, b.k(A::pio2_hi)), ax);
            return b.copysign(b.fma(y0, zp, s), x);
        } else {
            const auto y0   = b.select_lt(ax, half, ax, yu);
            const auto base = b.select_lt(ax, half, b.k(0.0), b.k(A::pio2_hi));
            return b.copysign(b.fma(y0, zp, b.add(y0, base)), x);
        }
    }

    /// acos(x), max error 1.5 ULP. NaN outside [-1, 1]; acos(1) = +0, acos(-1) = pi. With q = asin(|x|) or
    /// 2 asin(sqrt((1 - |x|)/2)) as in `asin_parts`: pi/2 - sgn(x) asin|x| below 1/2, 2 asin(...) above for x > 0 (no
    /// constant at all there), pi - 2 asin(...) for x < 0.
    template<ArithBackend B>
    VX_INLINE typename B::val acos_core(B b, typename B::val x) {
        namespace A = poly::asin_;
        const auto ax = b.abs(x);
        const auto half = b.k(0.5);
        typename B::val yu, zp;
        asin_parts<false, k_acos_rsqrt14, B>(b, ax, yu, zp);
        // y1 = -sgn(x) y0: -x below 1/2, +-2 sqrt(...) with the sign of x above (yu = -2 sqrt(...)).
        const auto y1 = b.select_lt(ax, half, b.neg(x), b.copysign(yu, x));
        if constexpr (B::zmm) {
            // Two masked additions (a select whose true arm is the sum is one `vaddpd` under a mask) in place of the
            // selects of the base and the sum: pi where x < 0, then pi/2 where |x| < 1/2 (which replaces it there).
            const auto s1 = b.select_lt(x, b.k(0.0), b.add(y1, b.k(A::pi_hi)), y1);
            const auto s  = b.select_lt(ax, half, b.add(y1, b.k(A::pio2_hi)), s1);
            return b.fma(y1, zp, s);
        } else {
            const auto up = b.select_lt(x, b.k(0.0), b.k(A::pi_hi), b.k(0.0));
            const auto base = b.select_lt(ax, half, b.k(A::pio2_hi), up);
            return b.fma(y1, zp, b.add(y1, base));
        }
    }

} // namespace math::kernels
VX_TARGET_END
