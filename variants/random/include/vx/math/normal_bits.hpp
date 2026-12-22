#pragma once

/// `normal_from_bits`: 64 random bits to a standard normal, by inversion.

#include "vx/base/config.hpp"
#include "vx/math/kernels/batch_ops.hpp"
#include "vx/random/tables.hpp"
#include "vx/simd/batch.hpp"

#include <array>
#include <cstdint>

VX_TARGET_BEGIN
namespace math {

    /// The standard normal quantile of 64 random bits: increasing in `x` up to the rounding, finite for every `x`
    /// (|z| <= 9.08), and `normal_from_bits(~x) == -normal_from_bits(x)` exactly.
    ///
    /// With m = min(x, ~x) | 1, a 63-bit integer, |z| = -Phi^-1(m 2^-64), and z is negative for x < 2^63. So the draws
    /// near 0 and near 1 are the same grid, as fine as 2^-64 (a uniform rounded to a double first would lose the upper
    /// tail beyond 8.2).
    ///
    /// The exponent and the top four bits of the mantissa of m name a row of `k_normal_rows`, a polynomial of degree 7
    /// in the rest of the mantissa. No logarithm, no division and no branch, the tails included. The error of a draw is
    /// absolute: at most 5e-16 for |z| < 2, 1e-15 for |z| < 8 and 1.8e-15 beyond (about one ULP there). The bits are
    /// the same on every target: the operations are exact, except one conversion and a chain of `fma`.
    template<class Abi>
    [[nodiscard]] VX_INLINE Batch<double, Abi> normal_from_bits(const Batch<std::uint64_t, Abi>& x) noexcept {
        using V = Batch<double, Abi>;
        using U = Batch<std::uint64_t, Abi>;
        const U upper = U() - (x >> 63); // all ones in the upper half
        const U m = (x ^ upper) | U::template splat_const<1>();
        const U bits = bit_cast<std::uint64_t>(convert<double>(bit_cast<std::int64_t>(m))); // m in [1, 2^63]
        const U row = (bits >> 48) - U::template splat_const<(1023ULL << 4)>();
        const U mantissa = (bits & U::template splat_const<0x0000FFFFFFFFFFFFULL>()) |
                           U::template splat_const<0x3FF0000000000000ULL>();
        const V w = bit_cast<double>(mantissa) - V(1.03125);
        const std::array<V, 8> c =
            kernels::BatchOps<Abi>::template lookup_rows<8, ::vx::random::detail::k_normal_row_count, 3>(
                ::vx::random::detail::k_normal_rows, row);
        V z = c[7];
        z = fma(z, w, c[6]);
        z = fma(z, w, c[5]);
        z = fma(z, w, c[4]);
        z = fma(z, w, c[3]);
        z = fma(z, w, c[2]);
        z = fma(z, w, c[1]);
        z = fma(z, w, c[0]);
        const U sign = andnot(x, U::template splat_const<0x8000000000000000ULL>());
        return bit_cast<double>(bit_cast<std::uint64_t>(z) ^ sign);
    }

} // namespace math
VX_TARGET_END
