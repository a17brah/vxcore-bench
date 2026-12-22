#pragma once

/// Random draws by address: the draw of (path, dimension) under a key is a function of these and of nothing else.
/// Design and measurements: docs/random_design.md.
///
///     const vx::random::Aes source({.seed = 42});
///     vx::random::fill_normals(source, first_path, dimension, row);       // row[i]: path first_path + i
///     double z = vx::random::normal(source, path, dimension);             // the same draw on its own
///
/// There is no state to store, split or advance: any thread makes any draw, in any order and as often as it likes, and
/// a loop over blocks of paths gives the same draws whatever the blocks and the threads. The bits of a draw, uniform
/// or normal, are the same on every CPU. A row (many paths of one dimension) is the fast direction.
///
/// `Aes` is the generator to use. `Philox` is there for GPUs and for comparison with other systems.
///
/// Two sources with different keys are independent streams. Never reuse a key for draws that must be independent: give
/// each purpose (a calibration, a replicate, a second model) its own `Key::stream`.

#include "vx/base/error.hpp"
#include "vx/kernel.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

namespace vx::random {

    /// What names a stream of draws. Every pair of values gives a stream of its own.
    struct Key {
        std::uint64_t seed = 0;
        std::uint64_t stream = 0;
    };

    /// AES-128 in counter mode (FIPS 197, all ten rounds). The key is `seed` (bytes 0 to 7, little-endian) and `stream`
    /// (bytes 8 to 15); the block of the counter (path / 2, dimension) holds the draws of the even and the odd path.
    /// All addresses are valid, and no two share a counter.
    ///
    /// It runs on the AES instructions of the CPU, 16, 32 or 64 bytes at a time; on a CPU without them the same bits
    /// come from tables, at about 20 ns per draw.
    class Aes {
      public:
        explicit Aes(Key key) noexcept;

        [[nodiscard]] Key key() const noexcept { return key_; }

        /// `out[i]` = the 64 bits of (`first_path + i`, `dimension`).
        void fill_bits(std::uint64_t first_path, std::uint64_t dimension, std::span<std::uint64_t> out) const;

        /// The eleven round keys, 16 bytes each.
        [[nodiscard]] const std::array<std::uint8_t, 176>& round_keys() const noexcept { return round_keys_; }

      private:
        alignas(16) std::array<std::uint8_t, 176> round_keys_;
        Key key_;
    };

    /// Philox4x32-10 (Salmon, Moraes, Dror and Shaw, 2011). The key is `seed`, low word first. A block holds the draws
    /// of the paths p and p + 8, for p mod 16 < 8; with b = 8 (p / 16) + p mod 8 its counter is the words
    /// { b mod 2^32, b / 2^32 + 2^16 (stream / 2^32), dimension, stream mod 2^32 }, and the draws are words 0, 1 and
    /// words 2, 3, low word first.
    ///
    /// `stream` is below 2^48, a path below 2^49 and a dimension below 2^32: beyond, `vx::Error` `argument.invalid`.
    class Philox {
      public:
        explicit Philox(Key key);

        [[nodiscard]] Key key() const noexcept { return key_; }

        /// `out[i]` = the 64 bits of (`first_path + i`, `dimension`).
        void fill_bits(std::uint64_t first_path, std::uint64_t dimension, std::span<std::uint64_t> out) const;

      private:
        Key key_;
    };

    /// A source of draws by address: `fill_bits` writes 64 bits for each of `out.size()` consecutive paths.
    template<class S>
    concept Source = requires(const S& s, std::uint64_t i, std::span<std::uint64_t> out) { s.fill_bits(i, i, out); };

    namespace detail {

        /// How the CPU runs AES: through tables, 16 bytes at a time, or a whole vector register at a time (VAES).
        enum class AesUnit : int { software = 0, aesni = 1, vaes = 2 };
        [[nodiscard]] AesUnit aes_unit() noexcept;

        /// The draws of `Aes` through tables, on any CPU.
        void aes_bits_software(const std::uint8_t* round_keys, std::uint64_t first_path, std::uint64_t dimension,
                               std::uint64_t* out, std::size_t n) noexcept;

        /// The same by the CPU's instructions; `unit` must be `aesni` or `vaes`, and not above `aes_unit()`.
        VX_KERNEL_DECLARE(void, aes_bits,
                          (const std::uint8_t* round_keys, AesUnit unit, std::uint64_t first_path,
                           std::uint64_t dimension, std::uint64_t* out, std::size_t n));
        VX_KERNEL_DECLARE(void, philox_bits,
                          (Key key, std::uint64_t first_path, std::uint64_t dimension, std::uint64_t* out,
                           std::size_t n));
        VX_KERNEL_DECLARE(void, uniforms_from_bits, (const std::uint64_t* bits, double* out, std::size_t n));
        VX_KERNEL_DECLARE(void, normals_from_bits, (const std::uint64_t* bits, double* out, std::size_t n));

        /// The paths whose bits are made at a time: 2 KB, which stay in the first-level cache. Rows are cut where the
        /// path number is a multiple of it.
        inline constexpr std::size_t k_block = 256;

        template<Source S>
        void fill(const S& source, const Kernel<void(const std::uint64_t*, double*, std::size_t)>& map,
                  std::uint64_t first_path, std::uint64_t dimension, std::span<double> out) {
            alignas(64) std::uint64_t bits[k_block];
            const auto to_doubles = map.resolve();
            for (std::size_t i = 0; i < out.size();) {
                const std::size_t n = std::min(out.size() - i, k_block - (first_path + i) % k_block);
                source.fill_bits(first_path + i, dimension, std::span(bits, n));
                to_doubles(bits, out.data() + i, n);
                i += n;
            }
        }

    } // namespace detail

    /// `out[i]` = the uniform of (`first_path + i`, `dimension`): (2 k + 1) 2^-53 with k the top 52 bits of the draw,
    /// so never 0 and never 1.
    template<Source S>
    void fill_uniforms(const S& source, std::uint64_t first_path, std::uint64_t dimension, std::span<double> out) {
        detail::fill(source, detail::uniforms_from_bits, first_path, dimension, out);
    }

    /// `out[i]` = the standard normal of (`first_path + i`, `dimension`), by inversion of the 64 bits
    /// (`vx::math::normal_from_bits`): increasing in the bits, which quasi-random sources need, and finite.
    template<Source S>
    void fill_normals(const S& source, std::uint64_t first_path, std::uint64_t dimension, std::span<double> out) {
        detail::fill(source, detail::normals_from_bits, first_path, dimension, out);
    }

    /// Several rows: `data[d * stride + i]` belongs to dimension d and path i, `stride >= paths`.
    struct Rows {
        double* data;
        std::size_t dimensions;
        std::size_t paths;
        std::size_t stride;
    };

    /// Row d is `fill_uniforms(source, first_path, first_dimension + d, ...)`.
    template<Source S>
    void fill_uniforms(const S& source, std::uint64_t first_path, std::uint64_t first_dimension, const Rows& out) {
        for (std::size_t d = 0; d < out.dimensions; ++d) {
            fill_uniforms(source, first_path, first_dimension + d, std::span(out.data + d * out.stride, out.paths));
        }
    }

    /// Row d is `fill_normals(source, first_path, first_dimension + d, ...)`.
    template<Source S>
    void fill_normals(const S& source, std::uint64_t first_path, std::uint64_t first_dimension, const Rows& out) {
        for (std::size_t d = 0; d < out.dimensions; ++d) {
            fill_normals(source, first_path, first_dimension + d, std::span(out.data + d * out.stride, out.paths));
        }
    }

    /// One draw. A row costs far less per draw.
    template<Source S>
    [[nodiscard]] std::uint64_t bits(const S& source, std::uint64_t path, std::uint64_t dimension) {
        std::uint64_t x = 0;
        source.fill_bits(path, dimension, std::span(&x, 1));
        return x;
    }
    template<Source S>
    [[nodiscard]] double uniform(const S& source, std::uint64_t path, std::uint64_t dimension) {
        double u = 0.0;
        fill_uniforms(source, path, dimension, std::span(&u, 1));
        return u;
    }
    template<Source S>
    [[nodiscard]] double normal(const S& source, std::uint64_t path, std::uint64_t dimension) {
        double z = 0.0;
        fill_normals(source, path, dimension, std::span(&z, 1));
        return z;
    }

} // namespace vx::random
