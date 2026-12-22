#pragma once

/// Tables shared by every target (defined in src/, compiled once).

#include <cstddef>

namespace vx::random::detail {

    /// 16 rows for each of the 63 octaves [2^-64, 2^-63) to [1/4, 1/2), and one for 1/2.
    inline constexpr std::size_t k_normal_row_count = 63 * 16 + 1;

    /// `k_normal_row_count` rows of 8 coefficients (one cache line each), see <vx/math/normal_bits.hpp>.
    extern const double k_normal_rows[k_normal_row_count * 8];

} // namespace vx::random::detail
