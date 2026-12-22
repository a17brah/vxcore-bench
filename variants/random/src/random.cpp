// The kernels of <vx/random.hpp>. Built with vx_multiversion: one body per target.
//
// AES is in no x86-64 level, so its functions carry the instructions they need as an attribute, and the caller says
// which the CPU has (`AesUnit`).

#include "vx/random.hpp"

#include "vx/kernel.hpp"
#include "vx/math/normal_bits.hpp"
#include "vx/simd/batch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace {

    using u64 = std::uint64_t;
    using U = vx::Batch<u64>;
    using V = vx::Batch<double>;

    /// Calls `group(first, out)` for the groups of `Size` consecutive paths, aligned to `Size`, that cover `n` paths
    /// from `path`. A group that the range covers in part goes through a buffer.
    template<std::size_t Size, class Group>
    VX_INLINE void by_groups(u64 path, u64* out, std::size_t n, const Group& group) {
        while (n > 0) {
            const std::size_t skip = path % Size;
            if (skip == 0 && n >= Size) {
                group(path, out);
                path += Size, out += Size, n -= Size;
                continue;
            }
            alignas(64) u64 whole[Size];
            group(path - skip, whole);
            const std::size_t take = std::min(n, Size - skip);
            std::memcpy(out, whole + skip, take * sizeof(u64));
            path += take, out += take, n -= take;
        }
    }

    constexpr int k_rounds = 10;
    constexpr int k_registers =
        8; ///< encrypted together: an AES round takes 3 to 5 cycles and one or two start in each

    /// `k_registers` registers of one block each.
    [[gnu::target("aes")]] void aes_group_128(const std::uint8_t* keys, u64 path, u64 dimension, u64* out) {
        const auto key = [&](int r) __attribute__((target("aes"), always_inline)) {
            return _mm_load_si128(reinterpret_cast<const __m128i*>(keys) + r);
        };
        const __m128i first = _mm_set_epi64x(static_cast<long long>(dimension), static_cast<long long>(path / 2));
        __m128i x[k_registers];
        for (int j = 0; j < k_registers; ++j) {
            x[j] = _mm_xor_si128(_mm_add_epi64(first, _mm_set_epi64x(0, j)), key(0));
        }
        for (int r = 1; r < k_rounds; ++r) {
            const __m128i k = key(r);
            for (__m128i& v : x) {
                v = _mm_aesenc_si128(v, k);
            }
        }
        const __m128i k = key(k_rounds);
        for (int j = 0; j < k_registers; ++j) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out) + j, _mm_aesenclast_si128(x[j], k));
        }
    }

    [[gnu::target("aes")]] void aes_run_128(const std::uint8_t* keys, u64 path, u64 dimension, u64* out,
                                            std::size_t n) {
        by_groups<2 * k_registers>(path, out, n, [&](u64 p, u64* o) { aes_group_128(keys, p, dimension, o); });
    }

#if VX_HAS_AVX512

    /// Four blocks per register.
    [[gnu::target("aes,vaes")]] void aes_run_vaes(const std::uint8_t* keys, u64 path, u64 dimension, u64* out,
                                                  std::size_t n) {
        __m512i k[k_rounds + 1];
        for (int r = 0; r <= k_rounds; ++r) {
            k[r] = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(keys) + r));
        }
        const __m512i dims = _mm512_broadcast_i32x4(_mm_set_epi64x(static_cast<long long>(dimension), 0));
        const auto group = [&](u64 p, u64* o) __attribute__((target("aes,vaes"))) {
            const __m512i first = _mm512_mask_set1_epi64(dims, 0x55, static_cast<long long>(p / 2));
            __m512i x[k_registers];
            for (int j = 0; j < k_registers; ++j) {
                const __m512i step = _mm512_setr_epi64(4 * j, 0, 4 * j + 1, 0, 4 * j + 2, 0, 4 * j + 3, 0);
                x[j] = _mm512_xor_si512(_mm512_add_epi64(first, step), k[0]);
            }
            for (int r = 1; r < k_rounds; ++r) {
                for (__m512i& v : x) {
                    v = _mm512_aesenc_epi128(v, k[r]);
                }
            }
            for (int j = 0; j < k_registers; ++j) {
                _mm512_storeu_si512(o + 8 * j, _mm512_aesenclast_epi128(x[j], k[k_rounds]));
            }
        };
        by_groups<8 * k_registers>(path, out, n, group);
    }

#elif VX_HAS_AVX2

    /// Two blocks per register.
    [[gnu::target("aes,vaes")]] void aes_run_vaes(const std::uint8_t* keys, u64 path, u64 dimension, u64* out,
                                                  std::size_t n) {
        __m256i k[k_rounds + 1];
        for (int r = 0; r <= k_rounds; ++r) {
            k[r] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(keys) + r));
        }
        const auto group = [&](u64 p, u64* o) __attribute__((target("aes,vaes"))) {
            const __m256i first = _mm256_broadcastsi128_si256(
                _mm_set_epi64x(static_cast<long long>(dimension), static_cast<long long>(p / 2)));
            __m256i x[k_registers];
            for (int j = 0; j < k_registers; ++j) {
                x[j] = _mm256_xor_si256(_mm256_add_epi64(first, _mm256_setr_epi64x(2 * j, 0, 2 * j + 1, 0)), k[0]);
            }
            for (int r = 1; r < k_rounds; ++r) {
                for (__m256i& v : x) {
                    v = _mm256_aesenc_epi128(v, k[r]);
                }
            }
            for (int j = 0; j < k_registers; ++j) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(o) + j, _mm256_aesenclast_epi128(x[j], k[k_rounds]));
            }
        };
        by_groups<4 * k_registers>(path, out, n, group);
    }

#endif

    /// The batches of blocks encrypted together, so that the multiplications of one round do not wait for each other.
    /// (On the development CPU 2, 4 and 8 batches of AVX2 take 1.10, 1.06 and 1.03 ns per draw.)
    constexpr std::size_t k_philox_batches = U::lanes == 1 ? 8 : 4;

    /// One block per 64-bit lane, its words in the low halves of four registers: a round is two multiplications, and
    /// nothing has to be moved between the halves (their upper bits are garbage that the multiplication ignores).
    VX_INLINE void philox_group(const vx::random::Key& key, u64 path, u64 dimension, u64* out) {
        constexpr std::size_t B = k_philox_batches, L = U::lanes, blocks = B * L;
        static_assert(blocks % 8 == 0);
        const u64 first = path / 2; // `path` is a multiple of 16
        U c0[B], c1[B], c2[B], c3[B];
        for (std::size_t j = 0; j < B; ++j) {
            const U b = U(first + j * L) + U::iota();
            c0[j] = b;
            c1[j] = (b >> 32) | U((key.stream >> 32) << 16);
            c2[j] = U(dimension);
            c3[j] = U(key.stream);
        }
        std::uint32_t k0 = static_cast<std::uint32_t>(key.seed), k1 = static_cast<std::uint32_t>(key.seed >> 32);
        for (int r = 0; r < 10; ++r) {
            for (std::size_t j = 0; j < B; ++j) {
                const U p0 = mul_wide_u32(c0[j], U::splat_const<0xD2511F53U>());
                const U p1 = mul_wide_u32(c2[j], U::splat_const<0xCD9E8D57U>());
                c0[j] = (p1 >> 32) ^ c1[j] ^ U(k0);
                c2[j] = (p0 >> 32) ^ c3[j] ^ U(k1);
                c1[j] = p1;
                c3[j] = p0;
            }
            k0 += 0x9E3779B9U;
            k1 += 0xBB67AE85U;
        }
        const U low = U::splat_const<0xFFFFFFFFU>();
        for (std::size_t j = 0; j < B; ++j) {
            const std::size_t b = j * L, at = 16 * (b / 8) + b % 8; // blocks 8 g to 8 g + 7: paths 16 g and up
            ((c1[j] << 32) | (c0[j] & low)).store(out + at);
            ((c3[j] << 32) | (c2[j] & low)).store(out + at + 8);
        }
    }

    template<class Map>
    VX_INLINE void map_bits(const u64* bits, double* out, std::size_t n, const Map& map) {
        std::size_t i = 0;
        for (; i + U::lanes <= n; i += U::lanes) {
            V(map(U::load(bits + i))).store(out + i);
        }
        if (i < n) {
            V(map(U::load_first(bits + i, n - i))).store_first(out + i, n - i);
        }
    }

} // namespace

namespace vx::random::detail {

    VX_KERNEL(void, aes_bits,
              (const std::uint8_t* round_keys, AesUnit unit, std::uint64_t first_path, std::uint64_t dimension,
               std::uint64_t* out, std::size_t n)) {
#if VX_HAS_AVX2
        if (unit == AesUnit::vaes) {
            aes_run_vaes(round_keys, first_path, dimension, out, n);
            return;
        }
#endif
        static_cast<void>(unit);
        aes_run_128(round_keys, first_path, dimension, out, n);
    }

    VX_KERNEL(void, philox_bits,
              (Key key, std::uint64_t first_path, std::uint64_t dimension, std::uint64_t* out, std::size_t n)) {
        by_groups<2 * k_philox_batches * U::lanes>(first_path, out, n,
                                                   [&](u64 p, u64* o) { philox_group(key, p, dimension, o); });
    }

    VX_KERNEL(void, uniforms_from_bits, (const std::uint64_t* bits, double* out, std::size_t n)) {
        map_bits(bits, out, n, [](const U& x) { return to_uniform_open(x); });
    }

    VX_KERNEL(void, normals_from_bits, (const std::uint64_t* bits, double* out, std::size_t n)) {
        map_bits(bits, out, n, [](const U& x) { return vx::math::normal_from_bits(x); });
    }

} // namespace vx::random::detail
