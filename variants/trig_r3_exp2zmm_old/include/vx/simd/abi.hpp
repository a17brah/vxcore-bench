#pragma once

/// ABI tags: how the lanes of a `Batch` are held.
///
///   Scalar   1 lane, a plain value. The oracle every other ABI is tested against.
///   Avx2     4 lanes of 64 bits in a 256-bit register (targets v3 and v4).
///   Avx512   8 lanes of 64 bits in a 512-bit register (target v4).
///   Pair<A>  two `A` registers as one batch of twice the lanes. `Pair<Avx2>` is an 8-lane batch on a host without
///            AVX-512, and a kernel instantiated on it is the two-register unrolled form of the `Avx2` kernel.
///   Native   the widest single register of this translation unit's target. Kernel code uses `Batch<T>`, which is
///            `Batch<T, abi::Native>`, and never names a width.

#include "vx/base/config.hpp"

#include <cstddef>

VX_TARGET_BEGIN
namespace abi {

    struct Scalar {};
    struct Avx2 {};
    struct Avx512 {};

    template<class Half>
    struct Pair {
        using half = Half;
    };

#if VX_HAS_AVX512
    using Native = Avx512;
#elif VX_HAS_AVX2
    using Native = Avx2;
#else
    using Native = Scalar;
#endif

    template<class Abi>
    inline constexpr bool is_pair_v = false;
    template<class Half>
    inline constexpr bool is_pair_v<Pair<Half>> = true;

} // namespace abi
VX_TARGET_END
