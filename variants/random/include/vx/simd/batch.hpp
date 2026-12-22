#pragma once

/// `Batch<T, Abi>`: `lanes` values of `T` (double, int64 or uint64) in one register, with the operators of `T`.
/// `Mask<T, Abi>`: one flag per lane, the result of a comparison.
///
/// Both are written once over `detail::Prims<Abi>`, so every ABI has the same operations with the same results: a
/// function of batches gives, lane for lane, the bits it gives on `Batch<T, abi::Scalar>`, whatever the width.
///
/// A value of `T` converts to a batch (every lane equal), so `x * 2.0`, `min(x, 0.0)` and `select(m, x, 1.0)` read as
/// they do for a plain `double`. The functions are hidden friends: they are found through their batch argument.

#include "vx/simd/prims.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

VX_TARGET_BEGIN

/// The element types a batch can hold.
template<class T>
concept Lane = std::same_as<T, double> || std::same_as<T, std::int64_t> || std::same_as<T, std::uint64_t>;

template<Lane T, class Abi = abi::Native>
class Batch;

namespace detail {
    struct FromRegister {};
} // namespace detail

/// One flag per lane of `LaneBytes` bytes. `Mask<double, A>`, `Mask<int64_t, A>` and `Mask<uint64_t, A>` are one type.
template<std::size_t LaneBytes, class Abi>
class BasicMask {
    static_assert(LaneBytes == 8u, "only 64-bit lanes are implemented");
    using P = detail::Prims<Abi>;

  public:
    using register_type = typename P::mask;
    static constexpr std::size_t lanes = P::lanes;

    register_type data;

    VX_INLINE BasicMask() noexcept : data(P::mask_none()) {}
    VX_INLINE BasicMask(detail::FromRegister, const register_type& r) noexcept : data(r) {}

    [[nodiscard]] VX_INLINE static BasicMask from_register(const register_type& r) noexcept {
        return BasicMask{detail::FromRegister{}, r};
    }
    /// True in lanes `0..n-1`.
    [[nodiscard]] VX_INLINE static BasicMask first(std::size_t n) noexcept { return from_register(P::mask_first(n)); }

    /// One bit per lane, lane 0 lowest.
    [[nodiscard]] VX_INLINE unsigned bits() const noexcept { return P::mask_bits(data); }
    [[nodiscard]] VX_INLINE bool operator[](std::size_t lane) const noexcept { return (bits() >> lane) & 1u; }

    [[nodiscard]] VX_INLINE friend BasicMask operator&(const BasicMask& a, const BasicMask& b) noexcept {
        return from_register(P::mask_and(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend BasicMask operator|(const BasicMask& a, const BasicMask& b) noexcept {
        return from_register(P::mask_or(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend BasicMask operator^(const BasicMask& a, const BasicMask& b) noexcept {
        return from_register(P::mask_xor(a.data, b.data));
    }
    /// Both sides are always evaluated.
    [[nodiscard]] VX_INLINE friend BasicMask operator&&(const BasicMask& a, const BasicMask& b) noexcept {
        return a & b;
    }
    [[nodiscard]] VX_INLINE friend BasicMask operator||(const BasicMask& a, const BasicMask& b) noexcept {
        return a | b;
    }
    [[nodiscard]] VX_INLINE BasicMask operator!() const noexcept { return from_register(P::mask_not(data)); }

    [[nodiscard]] VX_INLINE friend bool all_of(const BasicMask& m) noexcept { return P::mask_all(m.data); }
    [[nodiscard]] VX_INLINE friend bool any_of(const BasicMask& m) noexcept { return P::mask_any(m.data); }
    [[nodiscard]] VX_INLINE friend bool none_of(const BasicMask& m) noexcept { return !P::mask_any(m.data); }
    /// The number of true lanes.
    [[nodiscard]] VX_INLINE friend std::size_t count(const BasicMask& m) noexcept {
        return static_cast<std::size_t>(__builtin_popcount(m.bits()));
    }
};

template<Lane T, class Abi = abi::Native>
using Mask = BasicMask<sizeof(T), Abi>;

template<Lane T, class Abi>
class Batch {
    using P = detail::Prims<Abi>;
    static constexpr bool is_float = std::floating_point<T>;
    /// The lane type the primitives are written for: unsigned lanes use the signed overloads.
    using Elem = std::conditional_t<is_float, double, std::int64_t>;

  public:
    using value_type = T;
    using abi_type = Abi;
    using register_type = std::conditional_t<is_float, typename P::f64, typename P::i64>;
    using mask_type = Mask<T, Abi>;
    static constexpr std::size_t lanes = P::lanes;
    static constexpr std::size_t alignment = P::alignment;

    register_type data;

    /// Every lane zero.
    VX_INLINE Batch() noexcept : data(zero()) {}
    /// Every lane `v`.
    VX_INLINE Batch(T v) noexcept : data(P::splat(static_cast<Elem>(v))) {} // NOLINT(google-explicit-constructor)
    VX_INLINE Batch(detail::FromRegister, const register_type& r) noexcept : data(r) {}

    [[nodiscard]] VX_INLINE static Batch from_register(const register_type& r) noexcept {
        return Batch{detail::FromRegister{}, r};
    }

    /// Every lane holds the integer `C`, wrapped to the lane type: `Batch(T(C))` with the cheapest construction the ABI
    /// has for a compile-time value. On AVX2 and AVX-512 that is a broadcast from memory, where the constructor builds
    /// the value in a general register (two uops on port 5 for every constant of a kernel that is not inlined, see
    /// `detail::ConstBits`).
    template<std::uint64_t C>
    [[nodiscard]] VX_INLINE static Batch splat_const() noexcept
        requires(!is_float)
    {
        return from_register(P::template splat_const<C>());
    }

    /// Lane `i` holds `i`.
    [[nodiscard]] VX_INLINE static Batch iota() noexcept {
        if constexpr (is_float) {
            return from_register(P::convert_f64(P::iota_i64()));
        } else {
            return from_register(P::iota_i64());
        }
    }

    /// Lane `i` holds `f(i)`.
    template<class F>
    [[nodiscard]] static Batch generate(F&& f) noexcept(noexcept(f(std::size_t{}))) {
        alignas(alignment) T tmp[lanes];
        for (std::size_t i = 0; i < lanes; ++i) {
            tmp[i] = static_cast<T>(f(i));
        }
        return load_aligned(tmp);
    }

    // Memory. `load` and `store` take any address; the `_aligned` forms need `alignment`.
    [[nodiscard]] VX_INLINE static Batch load(const T* p) noexcept { return from_register(P::loadu(elem(p))); }
    [[nodiscard]] VX_INLINE static Batch load_aligned(const T* p) noexcept { return from_register(P::load(elem(p))); }
    /// Lanes `0..n-1` from `p[0..n)`, the others zero. Reads nothing past `p[n-1]`.
    [[nodiscard]] VX_INLINE static Batch load_first(const T* p, std::size_t n) noexcept {
        return from_register(P::load_first(elem(p), n));
    }
    VX_INLINE void store(T* p) const noexcept { P::storeu(elem(p), data); }
    VX_INLINE void store_aligned(T* p) const noexcept { P::store(elem(p), data); }
    /// Lanes `0..n-1` to `p[0..n)`. Writes nothing past `p[n-1]`.
    VX_INLINE void store_first(T* p, std::size_t n) const noexcept { P::store_first(elem(p), n, data); }

    /// The value of one lane. For inspection and tests, not for loops.
    [[nodiscard]] T operator[](std::size_t lane) const noexcept {
        alignas(alignment) T tmp[lanes];
        store_aligned(tmp);
        return tmp[lane];
    }

    // Arithmetic. Integer lanes wrap.
    [[nodiscard]] VX_INLINE friend Batch operator+(const Batch& a, const Batch& b) noexcept {
        return from_register(P::add(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch operator-(const Batch& a, const Batch& b) noexcept {
        return from_register(P::sub(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch operator*(const Batch& a, const Batch& b) noexcept {
        if constexpr (is_float) {
            return from_register(P::mul(a.data, b.data));
        } else {
            return from_register(P::mullo(a.data, b.data));
        }
    }
    [[nodiscard]] VX_INLINE friend Batch operator/(const Batch& a, const Batch& b) noexcept
        requires is_float
    {
        return from_register(P::div(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE Batch operator-() const noexcept {
        if constexpr (is_float) {
            return from_register(P::neg(data));
        } else {
            return from_register(P::sub(P::zero_i64(), data));
        }
    }
    [[nodiscard]] VX_INLINE Batch operator+() const noexcept { return *this; }

    VX_INLINE Batch& operator+=(const Batch& o) noexcept { return *this = *this + o; }
    VX_INLINE Batch& operator-=(const Batch& o) noexcept { return *this = *this - o; }
    VX_INLINE Batch& operator*=(const Batch& o) noexcept { return *this = *this * o; }
    VX_INLINE Batch& operator/=(const Batch& o) noexcept
        requires is_float
    {
        return *this = *this / o;
    }

    // Comparison. IEEE for double: `!=` is true when a side is NaN, the others are false.
    [[nodiscard]] VX_INLINE friend mask_type operator==(const Batch& a, const Batch& b) noexcept {
        if constexpr (is_float) {
            return mask_type::from_register(P::template cmp<detail::Cmp::eq>(a.data, b.data));
        } else {
            return mask_type::from_register(P::cmp_eq(a.data, b.data));
        }
    }
    [[nodiscard]] VX_INLINE friend mask_type operator!=(const Batch& a, const Batch& b) noexcept {
        if constexpr (is_float) {
            return mask_type::from_register(P::template cmp<detail::Cmp::ne>(a.data, b.data));
        } else {
            return mask_type::from_register(P::mask_not(P::cmp_eq(a.data, b.data)));
        }
    }
    [[nodiscard]] VX_INLINE friend mask_type operator<(const Batch& a, const Batch& b) noexcept
        requires(!std::unsigned_integral<T>)
    {
        if constexpr (is_float) {
            return mask_type::from_register(P::template cmp<detail::Cmp::lt>(a.data, b.data));
        } else {
            return mask_type::from_register(P::cmp_gt(b.data, a.data));
        }
    }
    [[nodiscard]] VX_INLINE friend mask_type operator>(const Batch& a, const Batch& b) noexcept
        requires(!std::unsigned_integral<T>)
    {
        if constexpr (is_float) {
            return mask_type::from_register(P::template cmp<detail::Cmp::gt>(a.data, b.data));
        } else {
            return mask_type::from_register(P::cmp_gt(a.data, b.data));
        }
    }
    [[nodiscard]] VX_INLINE friend mask_type operator<=(const Batch& a, const Batch& b) noexcept
        requires(!std::unsigned_integral<T>)
    {
        if constexpr (is_float) {
            return mask_type::from_register(P::template cmp<detail::Cmp::le>(a.data, b.data));
        } else {
            return mask_type::from_register(P::mask_not(P::cmp_gt(a.data, b.data)));
        }
    }
    [[nodiscard]] VX_INLINE friend mask_type operator>=(const Batch& a, const Batch& b) noexcept
        requires(!std::unsigned_integral<T>)
    {
        if constexpr (is_float) {
            return mask_type::from_register(P::template cmp<detail::Cmp::ge>(a.data, b.data));
        } else {
            return mask_type::from_register(P::mask_not(P::cmp_gt(b.data, a.data)));
        }
    }

    /// `m ? if_true : if_false`, lane by lane.
    [[nodiscard]] VX_INLINE friend Batch select(const mask_type& m, const Batch& if_true,
                                                const Batch& if_false) noexcept {
        return from_register(P::blend(m.data, if_true.data, if_false.data));
    }

    // Bits, integer lanes only. A shift count is 0 to 63; `>>` is logical and unsigned only.
    [[nodiscard]] VX_INLINE friend Batch operator&(const Batch& a, const Batch& b) noexcept
        requires(!is_float)
    {
        return from_register(P::bit_and(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch operator|(const Batch& a, const Batch& b) noexcept
        requires(!is_float)
    {
        return from_register(P::bit_or(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch operator^(const Batch& a, const Batch& b) noexcept
        requires(!is_float)
    {
        return from_register(P::bit_xor(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE Batch operator~() const noexcept
        requires(!is_float)
    {
        return from_register(P::bit_xor(data, P::splat(std::int64_t{-1})));
    }
    /// `~a & b`.
    [[nodiscard]] VX_INLINE friend Batch andnot(const Batch& a, const Batch& b) noexcept
        requires(!is_float)
    {
        return from_register(P::bit_andnot(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch operator<<(const Batch& a, int shift) noexcept
        requires(!is_float)
    {
        return from_register(P::sll(a.data, shift));
    }
    [[nodiscard]] VX_INLINE friend Batch operator>>(const Batch& a, int shift) noexcept
        requires std::unsigned_integral<T>
    {
        return from_register(P::srl(a.data, shift));
    }
    VX_INLINE Batch& operator&=(const Batch& o) noexcept
        requires(!is_float)
    {
        return *this = *this & o;
    }
    VX_INLINE Batch& operator|=(const Batch& o) noexcept
        requires(!is_float)
    {
        return *this = *this | o;
    }
    VX_INLINE Batch& operator^=(const Batch& o) noexcept
        requires(!is_float)
    {
        return *this = *this ^ o;
    }
    VX_INLINE Batch& operator<<=(int shift) noexcept
        requires(!is_float)
    {
        return *this = *this << shift;
    }
    VX_INLINE Batch& operator>>=(int shift) noexcept
        requires std::unsigned_integral<T>
    {
        return *this = *this >> shift;
    }

    // double functions. `min(a, b)` is `a < b ? a : b` and `max(a, b)` is `a > b ? a : b`: with a NaN on either side
    // the result is `b`, and `min(-0.0, +0.0)` is `+0.0`. This is not `std::min`.
    [[nodiscard]] VX_INLINE friend Batch min(const Batch& a, const Batch& b) noexcept
        requires is_float
    {
        return from_register(P::min(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch max(const Batch& a, const Batch& b) noexcept
        requires is_float
    {
        return from_register(P::max(a.data, b.data));
    }
    [[nodiscard]] VX_INLINE friend Batch abs(const Batch& a) noexcept
        requires is_float
    {
        return from_register(P::abs(a.data));
    }
    [[nodiscard]] VX_INLINE friend Batch sqrt(const Batch& a) noexcept
        requires is_float
    {
        return from_register(P::sqrt(a.data));
    }
    [[nodiscard]] VX_INLINE friend Batch floor(const Batch& a) noexcept
        requires is_float
    {
        return from_register(P::floor(a.data));
    }
    [[nodiscard]] VX_INLINE friend Batch ceil(const Batch& a) noexcept
        requires is_float
    {
        return from_register(P::ceil(a.data));
    }
    [[nodiscard]] VX_INLINE friend Batch trunc(const Batch& a) noexcept
        requires is_float
    {
        return from_register(P::trunc(a.data));
    }
    /// Nearest integer, ties to even.
    [[nodiscard]] VX_INLINE friend Batch round_even(const Batch& a) noexcept
        requires is_float
    {
        return from_register(P::round_even(a.data));
    }
    /// `a * b + c` with one rounding.
    [[nodiscard]] VX_INLINE friend Batch fma(const Batch& a, const Batch& b, const Batch& c) noexcept
        requires is_float
    {
        return from_register(P::fma(a.data, b.data, c.data));
    }
    /// `-(a * b) + c` with one rounding.
    [[nodiscard]] VX_INLINE friend Batch fnma(const Batch& a, const Batch& b, const Batch& c) noexcept
        requires is_float
    {
        return from_register(P::fnma(a.data, b.data, c.data));
    }
    /// The magnitude of `magnitude` with the sign bit of `sign`.
    [[nodiscard]] VX_INLINE friend Batch copysign(const Batch& magnitude, const Batch& sign) noexcept
        requires is_float
    {
        const auto sign_bit = P::template splat_const<0x8000000000000000ULL>();
        return from_register(P::bitcast_f64(P::bit_or(P::bit_and(sign_bit, P::bitcast_i64(sign.data)),
                                                      P::bit_andnot(sign_bit, P::bitcast_i64(magnitude.data)))));
    }
    [[nodiscard]] VX_INLINE friend mask_type is_nan(const Batch& a) noexcept
        requires is_float
    {
        return a != a;
    }

    /// The sum of the lanes as a pairwise tree: adjacent lanes first, then adjacent pairs. Eight lanes give
    /// `((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))` on every ABI that has eight.
    [[nodiscard]] VX_INLINE friend double reduce_add(const Batch& a) noexcept
        requires is_float
    {
        return P::reduce_add(a.data);
    }
    [[nodiscard]] VX_INLINE friend double reduce_min(const Batch& a) noexcept
        requires is_float
    {
        return P::reduce_min(a.data);
    }
    [[nodiscard]] VX_INLINE friend double reduce_max(const Batch& a) noexcept
        requires is_float
    {
        return P::reduce_max(a.data);
    }

  private:
    VX_INLINE static register_type zero() noexcept {
        if constexpr (is_float) {
            return P::zero_f64();
        } else {
            return P::zero_i64();
        }
    }
    VX_INLINE static const Elem* elem(const T* p) noexcept { return reinterpret_cast<const Elem*>(p); }
    VX_INLINE static Elem* elem(T* p) noexcept { return reinterpret_cast<Elem*>(p); }
};

/// The same bits as another lane type: `bit_cast<std::uint64_t>(x)`.
template<Lane To, Lane From, class Abi>
[[nodiscard]] VX_INLINE Batch<To, Abi> bit_cast(const Batch<From, Abi>& in) noexcept {
    using P = detail::Prims<Abi>;
    if constexpr (std::floating_point<To> == std::floating_point<From>) {
        return Batch<To, Abi>::from_register(in.data);
    } else if constexpr (std::floating_point<To>) {
        return Batch<To, Abi>::from_register(P::bitcast_f64(in.data));
    } else {
        return Batch<To, Abi>::from_register(P::bitcast_i64(in.data));
    }
}

/// int64 to double, rounded to nearest, exact for every value.
template<std::same_as<double> To, class Abi>
[[nodiscard]] VX_INLINE Batch<double, Abi> convert(const Batch<std::int64_t, Abi>& in) noexcept {
    return Batch<double, Abi>::from_register(detail::Prims<Abi>::convert_f64(in.data));
}

/// uint64 to a double in [0, 1): the top 53 bits times 2^-53. Never 1.
template<class Abi>
[[nodiscard]] VX_INLINE Batch<double, Abi> to_uniform(const Batch<std::uint64_t, Abi>& x) noexcept {
    return convert<double>(bit_cast<std::int64_t>(x >> 11)) * 0x1.0p-53;
}

/// uint64 to a double in (0, 1): the top 52 bits plus one half, times 2^-52. Never 0 and never 1, so it is safe to
/// feed to an inverse distribution function.
template<class Abi>
[[nodiscard]] VX_INLINE Batch<double, Abi> to_uniform_open(const Batch<std::uint64_t, Abi>& x) noexcept {
    using U = Batch<std::uint64_t, Abi>;
    const auto with_exponent = (x >> 12) | U::template splat_const<0x4330000000000000ULL>(); // 2^52 + k
    return (bit_cast<double>(with_exponent) - (4503599627370496.0 - 0.5)) * 0x1.0p-52;
}

/// `lanes` int32 values, the index type of table lookups.
template<class Abi = abi::Native>
class IndexBatch {
    using P = detail::Prims<Abi>;

  public:
    using register_type = typename P::idx;
    static constexpr std::size_t lanes = P::lanes;

    register_type data;

    VX_INLINE IndexBatch() noexcept : data(P::idx_splat(0)) {}
    VX_INLINE IndexBatch(int v) noexcept : data(P::idx_splat(v)) {} // NOLINT(google-explicit-constructor)
    VX_INLINE IndexBatch(detail::FromRegister, const register_type& r) noexcept : data(r) {}

    [[nodiscard]] VX_INLINE static IndexBatch from_register(const register_type& r) noexcept {
        return IndexBatch{detail::FromRegister{}, r};
    }
    /// `lanes` values from any address.
    [[nodiscard]] VX_INLINE static IndexBatch load(const std::int32_t* p) noexcept {
        return from_register(P::idx_load(p));
    }
    VX_INLINE void store(std::int32_t* out) const noexcept { P::idx_store(out, data); }
    [[nodiscard]] std::int32_t operator[](std::size_t lane) const noexcept {
        std::int32_t tmp[lanes];
        store(tmp);
        return tmp[lane];
    }
    [[nodiscard]] VX_INLINE friend IndexBatch operator+(const IndexBatch& a, const IndexBatch& b) noexcept {
        return from_register(P::idx_add(a.data, b.data));
    }
};

/// double to int32, nearest (ties to even). A value outside int32 gives INT32_MIN.
template<class Abi>
[[nodiscard]] VX_INLINE IndexBatch<Abi> round_to_index(const Batch<double, Abi>& x) noexcept {
    return IndexBatch<Abi>::from_register(detail::Prims<Abi>::round_idx(x.data));
}

/// double to int32, toward zero. A value outside int32 gives INT32_MIN.
template<class Abi>
[[nodiscard]] VX_INLINE IndexBatch<Abi> trunc_to_index(const Batch<double, Abi>& x) noexcept {
    return IndexBatch<Abi>::from_register(detail::Prims<Abi>::trunc_idx(x.data));
}

template<std::same_as<double> To, class Abi>
[[nodiscard]] VX_INLINE Batch<double, Abi> convert(const IndexBatch<Abi>& in) noexcept {
    return Batch<double, Abi>::from_register(detail::Prims<Abi>::convert_f64(in.data));
}

template<std::same_as<std::int64_t> To, class Abi>
[[nodiscard]] VX_INLINE Batch<std::int64_t, Abi> convert(const IndexBatch<Abi>& in) noexcept {
    return Batch<std::int64_t, Abi>::from_register(detail::Prims<Abi>::widen_i64(in.data));
}

/// `base[index[l]]` in lane `l`.
template<class Abi>
[[nodiscard]] VX_INLINE Batch<double, Abi> gather(const double* base, const IndexBatch<Abi>& index) noexcept {
    return Batch<double, Abi>::from_register(detail::Prims<Abi>::gather(base, index.data));
}

template<std::integral T, class Abi>
    requires Lane<T>
[[nodiscard]] VX_INLINE Batch<double, Abi> gather(const double* base, const Batch<T, Abi>& index) noexcept {
    return Batch<double, Abi>::from_register(detail::Prims<Abi>::gather(base, index.data));
}

/// `table[index[l] & 7]` in lane `l`: eight doubles read from registers, never a gather (which costs as much as a
/// whole polynomial where it is slow). Only the low three bits of an index count, so that no mask is needed.
template<std::integral T, class Abi>
    requires Lane<T>
[[nodiscard]] VX_INLINE Batch<double, Abi> lookup8(const double* table, const Batch<T, Abi>& index) noexcept {
    return Batch<double, Abi>::from_register(detail::Prims<Abi>::lookup8(table, index.data));
}

/// Transposes the 4x4 block whose rows are `a` to `d`: lane `j` of output `i` is lane `i` of input `j`.
template<Lane T, class Abi>
    requires(Batch<T, Abi>::lanes == 4)
VX_INLINE void transpose4(Batch<T, Abi>& a, Batch<T, Abi>& b, Batch<T, Abi>& c, Batch<T, Abi>& d) noexcept {
    detail::Prims<Abi>::transpose4(a.data, b.data, c.data, d.data);
}

/// Two adjacent table entries per lane.
template<class Abi>
struct AdjacentPair {
    Batch<double, Abi> lo;
    Batch<double, Abi> hi;
};

/// `lo[l] = base[k[l]]`, `hi[l] = base[k[l] + 1]`, one 16-byte load per lane.
template<class Abi>
[[nodiscard]] VX_INLINE AdjacentPair<Abi> gather_adjacent(const double* base, const IndexBatch<Abi>& k) noexcept {
    AdjacentPair<Abi> r{};
    detail::Prims<Abi>::gather_adjacent(base, k.data, r.lo.data, r.hi.data);
    return r;
}

/// The same for an index of 64-bit lanes, the bits of an integer computation (no narrowing to int32 first).
template<std::integral T, class Abi>
    requires Lane<T>
[[nodiscard]] VX_INLINE AdjacentPair<Abi> gather_adjacent(const double* base, const Batch<T, Abi>& k) noexcept {
    AdjacentPair<Abi> r{};
    detail::Prims<Abi>::gather_adjacent(base, k.data, r.lo.data, r.hi.data);
    return r;
}

/// 32-bit operations on a uint64 batch: every 64-bit lane is two independent 32-bit lanes (low, high).
template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> add_u32(const Batch<std::uint64_t, Abi>& a,
                                                          const Batch<std::uint64_t, Abi>& b) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::add32(a.data, b.data));
}

template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> mul_lo_u32(const Batch<std::uint64_t, Abi>& a,
                                                             const Batch<std::uint64_t, Abi>& b) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::mullo32(a.data, b.data));
}

/// The 64-bit product of the low dwords of every lane (the high dwords do not count).
template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> mul_wide_u32(const Batch<std::uint64_t, Abi>& a,
                                                               const Batch<std::uint64_t, Abi>& b) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::mul_wide32(a.data, b.data));
}

template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> sll_u32(const Batch<std::uint64_t, Abi>& a, int shift) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::sll32(a.data, shift));
}

template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> srl_u32(const Batch<std::uint64_t, Abi>& a, int shift) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::srl32(a.data, shift));
}

/// Reverses the four bytes of every dword.
template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> bswap_u32(const Batch<std::uint64_t, Abi>& a) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::bswap32(a.data));
}

/// Low dword of `low`, high dword of `high`, in every lane.
template<class Abi>
[[nodiscard]] VX_INLINE Batch<std::uint64_t, Abi> join_u32(const Batch<std::uint64_t, Abi>& low,
                                                           const Batch<std::uint64_t, Abi>& high) noexcept {
    return Batch<std::uint64_t, Abi>::from_register(detail::Prims<Abi>::blend_high32(low.data, high.data));
}

/// Stores the lanes of `v` that `keep` selects to `out[0..n)` in lane order and returns `n`; `out[n..lanes)` may be
/// overwritten with unspecified values.
template<Lane T, class Abi>
VX_INLINE std::size_t compress_store(T* out, const Batch<T, Abi>& v, const Mask<T, Abi>& keep) noexcept {
    using Elem = std::conditional_t<std::floating_point<T>, double, std::int64_t>;
    return detail::Prims<Abi>::compress_store(reinterpret_cast<Elem*>(out), v.data, keep.data);
}

/// The halves of a `Pair` batch, and the `Pair` batch two halves make.
template<Lane T, class Half>
[[nodiscard]] VX_INLINE Batch<T, Half> low_half(const Batch<T, abi::Pair<Half>>& b) noexcept {
    return Batch<T, Half>::from_register(b.data.lo);
}

template<Lane T, class Half>
[[nodiscard]] VX_INLINE Batch<T, Half> high_half(const Batch<T, abi::Pair<Half>>& b) noexcept {
    return Batch<T, Half>::from_register(b.data.hi);
}

template<Lane T, class Half>
[[nodiscard]] VX_INLINE Batch<T, abi::Pair<Half>> join(const Batch<T, Half>& lo, const Batch<T, Half>& hi) noexcept {
    using R = typename Batch<T, abi::Pair<Half>>::register_type;
    return Batch<T, abi::Pair<Half>>::from_register(R{lo.data, hi.data});
}

VX_TARGET_END
