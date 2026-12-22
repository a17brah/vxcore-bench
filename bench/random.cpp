// The speed of <vx/random.hpp> next to oneMKL's vector statistics (VXR_MKL) and the standard library: ns per draw, one
// core, for rows of 256 and of 1024 values. The best of many passes over 64 rows of a 16-row buffer (the draws are
// written where a simulation would read them, in the first or second level cache).
//
//   bench            at the best target of the CPU; VX_FORCE_TARGET=v3 and MKL_ENABLE_INSTRUCTIONS=AVX2 for AVX2
//
// oneMKL gets its best case: one stream, read in sequence, so that no call pays for a jump. Its methods run at their
// only accuracy for double precision ICDF and Box-Muller. See tools/random_compare/README.md.

#include <vx/random.hpp>
#include <vx/target.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>

#if defined(VXR_MKL)
#include <mkl_service.h>
#include <mkl_vsl.h>
#endif

namespace {

    using vx::random::detail::AesUnit;

    constexpr std::size_t k_rows = 16, k_longest = 1024;
    alignas(64) double g_out[k_rows * k_longest];
    alignas(64) std::uint64_t g_bits[k_rows * k_longest];

    /// ns per value of `row(pass, d, offset, n)`, the best of 200 passes of 64 rows.
    template<class Row>
    double time_rows(std::size_t n, const Row& row) {
        double best = 1e30;
        for (std::uint64_t pass = 0; pass < 200; ++pass) {
            const auto start = std::chrono::steady_clock::now();
            for (std::uint64_t d = 0; d < 64; ++d) {
                row(pass, d, d % k_rows * n, n);
            }
            const std::chrono::duration<double, std::nano> t = std::chrono::steady_clock::now() - start;
            best = std::min(best, t.count() / (64.0 * static_cast<double>(n)));
            __asm__ volatile("" : : "r"(g_out), "r"(g_bits) : "memory");
        }
        return best;
    }

    template<class Row>
    void line(const char* library, const char* what, const Row& row) {
        const double a = time_rows(256, row), b = time_rows(1024, row);
        std::printf("%-8s %-34s %8.3f %8.3f\n", library, what, a, b);
    }

    template<class S>
    void source_lines(const char* name, const S& source) {
        char what[64];
        std::snprintf(what, sizeof(what), "%s bits", name);
        line("vxcore", what, [&](std::uint64_t pass, std::uint64_t d, std::size_t at, std::size_t n) {
            source.fill_bits(pass * n, d, std::span(g_bits + at, n));
        });
        std::snprintf(what, sizeof(what), "%s uniform", name);
        line("vxcore", what, [&](std::uint64_t pass, std::uint64_t d, std::size_t at, std::size_t n) {
            vx::random::fill_uniforms(source, pass * n, d, std::span(g_out + at, n));
        });
        std::snprintf(what, sizeof(what), "%s normal", name);
        line("vxcore", what, [&](std::uint64_t pass, std::uint64_t d, std::size_t at, std::size_t n) {
            vx::random::fill_normals(source, pass * n, d, std::span(g_out + at, n));
        });
    }

#if defined(VXR_MKL)
    void mkl_lines() {
        const struct {
            const char* name;
            MKL_INT id;
        } generators[] = {{"ars5", VSL_BRNG_ARS5},          {"philox4x32x10", VSL_BRNG_PHILOX4X32X10},
                          {"mcg59", VSL_BRNG_MCG59},        {"mt19937", VSL_BRNG_MT19937},
                          {"sfmt", VSL_BRNG_SFMT19937},     {"mt2203", VSL_BRNG_MT2203},
                          {"sobol (1 dim)", VSL_BRNG_SOBOL}};
        const struct {
            const char* name;
            int id;
        } methods[] = {{"normal icdf", VSL_RNG_METHOD_GAUSSIAN_ICDF},
                       {"normal box-muller2", VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2}};
        char what[64];
        for (const auto& g : generators) {
            VSLStreamStatePtr stream = nullptr;
            if (vslNewStream(&stream, g.id, 1) != VSL_STATUS_OK) {
                std::printf("onemkl   %s: no stream\n", g.name);
                continue;
            }
            int status = 0;
            std::snprintf(what, sizeof(what), "%s uniform", g.name);
            line("onemkl", what, [&](std::uint64_t, std::uint64_t, std::size_t at, std::size_t n) {
                status |=
                    vdRngUniform(VSL_RNG_METHOD_UNIFORM_STD, stream, static_cast<MKL_INT>(n), g_out + at, 0.0, 1.0);
            });
            for (const auto& m : methods) {
                std::snprintf(what, sizeof(what), "%s %s", g.name, m.name);
                line("onemkl", what, [&](std::uint64_t, std::uint64_t, std::size_t at, std::size_t n) {
                    status |= vdRngGaussian(m.id, stream, static_cast<MKL_INT>(n), g_out + at, 0.0, 1.0);
                });
            }
            if (status != VSL_STATUS_OK) {
                std::printf("onemkl   %s: status %d\n", g.name, status);
            }
            vslDeleteStream(&stream);
        }
    }
#endif

} // namespace

int main() {
    const AesUnit unit = vx::random::detail::aes_unit();
    const auto ran = vx::random::detail::normals_from_bits.runs(vx::target::active());
    std::printf("target %s, AES %s\n", vx::target::name(ran.value()).data(),
                unit == AesUnit::vaes    ? "vaes"
                : unit == AesUnit::aesni ? "aesni"
                                         : "software");
    std::printf("%-8s %-34s %8s %8s\n", "library", "ns per draw, rows of", "256", "1024");
    const vx::random::Aes aes({.seed = 1});
    source_lines("aes", aes);
    if (unit == AesUnit::vaes) {
        line("vxcore", "aes bits, 128-bit instructions",
             [&](std::uint64_t pass, std::uint64_t d, std::size_t at, std::size_t n) {
                 vx::random::detail::aes_bits(aes.round_keys().data(), AesUnit::aesni, pass * n, d, g_bits + at, n);
             });
    }
    source_lines("philox", vx::random::Philox({.seed = 1}));
#if defined(VXR_MKL)
    char version[200];
    mkl_get_version_string(version, sizeof(version));
    std::printf("%s\n", version);
    mkl_lines();
#endif
    std::mt19937_64 twister(1);
    std::normal_distribution<double> normal;
    line("std", "mt19937_64 normal_distribution", [&](std::uint64_t, std::uint64_t, std::size_t at, std::size_t n) {
        std::generate_n(g_out + at, n, [&] { return normal(twister); });
    });
    return 0;
}
