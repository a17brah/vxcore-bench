// The sources of <vx/random.hpp>: their keys, the choice of the AES unit, and AES without instructions for it. Compiled
// for the baseline: this file runs on every CPU.

#include "vx/random.hpp"

#include <array>
#include <bit>
#include <cpuid.h>
#include <cstring>

namespace vx::random {

    namespace {

        constexpr std::uint8_t times_x(std::uint8_t a) noexcept {
            return static_cast<std::uint8_t>((a << 1) ^ ((a >> 7) * 0x1B));
        }

        /// The S-box of FIPS 197: the inverse in GF(2^8), then an affine map. The powers of the generator 3 and those
        /// of its inverse run through the field together.
        constexpr std::array<std::uint8_t, 256> make_sbox() noexcept {
            std::array<std::uint8_t, 256> s{};
            std::uint8_t p = 1, q = 1;
            do {
                p = static_cast<std::uint8_t>(p ^ times_x(p)); // p *= 3
                q = static_cast<std::uint8_t>(q ^ (q << 1));   // q /= 3
                q = static_cast<std::uint8_t>(q ^ (q << 2));
                q = static_cast<std::uint8_t>(q ^ (q << 4));
                q = static_cast<std::uint8_t>(q ^ ((q >> 7) * 0x09));
                s[p] = static_cast<std::uint8_t>(q ^ std::rotl(q, 1) ^ std::rotl(q, 2) ^ std::rotl(q, 3) ^
                                                 std::rotl(q, 4) ^ 0x63);
            } while (p != 1);
            s[0] = 0x63;
            return s;
        }
        constexpr auto k_sbox = make_sbox();

        /// SubBytes and MixColumns of a byte in row 0 of a column; the other rows are rotations of it.
        constexpr std::array<std::uint32_t, 256> make_round_table() noexcept {
            std::array<std::uint32_t, 256> t{};
            for (std::size_t i = 0; i < 256; ++i) {
                const std::uint32_t s = k_sbox[i], s2 = times_x(k_sbox[i]);
                t[i] = s2 | (s << 8) | (s << 16) | ((s2 ^ s) << 24);
            }
            return t;
        }
        constexpr auto k_round = make_round_table();

        std::array<std::uint8_t, 176> expand(const Key& key) noexcept {
            std::array<std::uint8_t, 176> w{};
            std::memcpy(w.data(), &key.seed, 8);
            std::memcpy(w.data() + 8, &key.stream, 8);
            std::uint8_t rcon = 1;
            for (std::size_t i = 16; i < w.size(); i += 4) {
                std::uint8_t t[4] = {w[i - 4], w[i - 3], w[i - 2], w[i - 1]};
                if (i % 16 == 0) {
                    const std::uint8_t first = t[0];
                    t[0] = static_cast<std::uint8_t>(k_sbox[t[1]] ^ rcon);
                    t[1] = k_sbox[t[2]];
                    t[2] = k_sbox[t[3]];
                    t[3] = k_sbox[first];
                    rcon = times_x(rcon);
                }
                for (std::size_t j = 0; j < 4; ++j) {
                    w[i + j] = static_cast<std::uint8_t>(w[i + j - 16] ^ t[j]);
                }
            }
            return w;
        }

    } // namespace

    namespace detail {

        AesUnit aes_unit() noexcept {
            static const AesUnit unit = [] {
                unsigned a = 0, b = 0, c = 0, d = 0;
                if (__get_cpuid(1, &a, &b, &c, &d) == 0 || ((c >> 25) & 1U) == 0) {
                    return AesUnit::software;
                }
                // VAES is used by the bodies of v3 and v4 only, which run where the registers they need are available.
                const bool vaes = __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && ((c >> 9) & 1U) != 0;
                return vaes ? AesUnit::vaes : AesUnit::aesni;
            }();
            return unit;
        }

        void aes_bits_software(const std::uint8_t* round_keys, std::uint64_t first_path, std::uint64_t dimension,
                               std::uint64_t* out, std::size_t n) noexcept {
            std::uint32_t k[44];
            std::memcpy(k, round_keys, sizeof(k));
            const auto byte = [](std::uint32_t w, int row) { return static_cast<std::uint8_t>(w >> (8 * row)); };
            for (std::size_t i = 0; i < n;) {
                const std::uint64_t path = first_path + i, pair = path / 2;
                std::uint32_t s[4] = {
                    static_cast<std::uint32_t>(pair) ^ k[0], static_cast<std::uint32_t>(pair >> 32) ^ k[1],
                    static_cast<std::uint32_t>(dimension) ^ k[2], static_cast<std::uint32_t>(dimension >> 32) ^ k[3]};
                for (int r = 1; r <= 10; ++r) {
                    std::uint32_t t[4];
                    for (int c = 0; c < 4; ++c) { // ShiftRows: row j of column c comes from column c + j
                        const std::uint8_t b[4] = {byte(s[c], 0), byte(s[(c + 1) % 4], 1), byte(s[(c + 2) % 4], 2),
                                                   byte(s[(c + 3) % 4], 3)};
                        std::uint32_t v = 0;
                        for (int j = 0; j < 4; ++j) {
                            v ^= r < 10 ? std::rotl(k_round[b[j]], 8 * j)
                                        : static_cast<std::uint32_t>(k_sbox[b[j]]) << (8 * j);
                        }
                        t[c] = v ^ k[4 * r + c];
                    }
                    std::memcpy(s, t, sizeof(s));
                }
                std::uint64_t block[2];
                std::memcpy(block, s, sizeof(block));
                if (path % 2 == 0) {
                    out[i++] = block[0];
                }
                if (i < n) {
                    out[i++] = block[1];
                }
            }
        }

    } // namespace detail

    Aes::Aes(Key key) noexcept : round_keys_(expand(key)), key_(key) {}

    void Aes::fill_bits(std::uint64_t first_path, std::uint64_t dimension, std::span<std::uint64_t> out) const {
        const detail::AesUnit unit = detail::aes_unit();
        if (unit == detail::AesUnit::software) {
            detail::aes_bits_software(round_keys_.data(), first_path, dimension, out.data(), out.size());
        } else {
            detail::aes_bits(round_keys_.data(), unit, first_path, dimension, out.data(), out.size());
        }
    }

    Philox::Philox(Key key) : key_(key) {
        if (key.stream >> 48 != 0) {
            errors::throw_invalid("vx::random::Philox", "a stream must be below 2^48");
        }
    }

    void Philox::fill_bits(std::uint64_t first_path, std::uint64_t dimension, std::span<std::uint64_t> out) const {
        constexpr std::uint64_t k_paths = std::uint64_t{1} << 49;
        if (first_path > k_paths || out.size() > k_paths - first_path) {
            errors::throw_invalid("vx::random::Philox::fill_bits", "a path must be below 2^49");
        }
        if (dimension >> 32 != 0) {
            errors::throw_invalid("vx::random::Philox::fill_bits", "a dimension must be below 2^32");
        }
        detail::philox_bits(key_, first_path, dimension, out.data(), out.size());
    }

} // namespace vx::random
