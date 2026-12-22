// Compiled for the baseline of the build (no wide instruction): this file runs on every CPU, before any choice is made.

#include "vx/target.hpp"

#include "vx/base/error.hpp"
#include "vx/kernel.hpp"

#include <array>
#include <cpuid.h>
#include <cstdlib>
#include <string>

namespace vx::target {

    namespace {

        struct Cpu {
            bool v3 = false;
            bool v4 = false;
        };

        /// XCR0: which register states the operating system saves on a context switch.
        std::uint64_t xcr0() noexcept {
            std::uint32_t eax = 0, edx = 0;
            __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0)); // xgetbv
            return (static_cast<std::uint64_t>(edx) << 32) | eax;
        }

        Cpu probe() noexcept {
            Cpu cpu;
            unsigned a = 0, b = 0, c = 0, d = 0;
            if (__get_cpuid(1, &a, &b, &c, &d) == 0) {
                return cpu;
            }
            const bool osxsave = (c >> 27) & 1u;
            const bool avx = (c >> 28) & 1u;
            const bool fma = (c >> 12) & 1u;
            const bool f16c = (c >> 29) & 1u;
            const bool movbe = (c >> 22) & 1u;
            if (!osxsave || !avx) {
                return cpu;
            }
            const std::uint64_t x = xcr0();
            const bool os_ymm = (x & 0x6u) == 0x6u;
            const bool os_zmm = (x & 0xE6u) == 0xE6u;

            unsigned a7 = 0, b7 = 0, c7 = 0, d7 = 0;
            if (__get_cpuid_count(7, 0, &a7, &b7, &c7, &d7) == 0) {
                return cpu;
            }
            const bool bmi1 = (b7 >> 3) & 1u;
            const bool avx2 = (b7 >> 5) & 1u;
            const bool bmi2 = (b7 >> 8) & 1u;
            const bool f = (b7 >> 16) & 1u;
            const bool dq = (b7 >> 17) & 1u;
            const bool cd = (b7 >> 28) & 1u;
            const bool bw = (b7 >> 30) & 1u;
            const bool vl = (b7 >> 31) & 1u;

            unsigned ae = 0, be = 0, ce = 0, de = 0;
            const bool lzcnt = __get_cpuid(0x80000001u, &ae, &be, &ce, &de) != 0 && ((ce >> 5) & 1u);

            // x86-64-v3 as the compiler defines it, since the v3 objects are built with -march=x86-64-v3.
            cpu.v3 = os_ymm && avx2 && fma && bmi1 && bmi2 && f16c && movbe && lzcnt;
            cpu.v4 = cpu.v3 && os_zmm && f && dq && cd && bw && vl;
            return cpu;
        }

        const Cpu& cpu() noexcept {
            static const Cpu c = probe();
            return c;
        }

        struct Supported {
            std::array<Target, k_target_count> list{};
            std::size_t count = 0;
        };

        const Supported& supported_list() noexcept {
            static const Supported s = [] {
                Supported out;
                for (const Target t : {Target::scalar, Target::v3, Target::v4}) {
                    if (available(t)) {
                        out.list[out.count++] = t;
                    }
                }
                return out;
            }();
            return s;
        }

        Target checked(const Target t, const std::string_view asked_by) {
            if (!available(t)) {
                throw Error("target.unavailable",
                            std::string(asked_by) + " asks for target '" + std::string(name(t)) +
                                "', which this CPU or operating system cannot execute (best is '" +
                                std::string(name(best())) + "')");
            }
            return t;
        }

        Target from_environment() {
            const char* e = std::getenv("VX_FORCE_TARGET");
            if (e == nullptr) {
                return best();
            }
            const std::string_view s(e);
            if (s.empty() || s == "auto") {
                return best();
            }
            const std::optional<Target> t = parse(s);
            if (!t) {
                throw Error("target.unknown",
                            "VX_FORCE_TARGET must be auto, scalar, v3 or v4, got '" + std::string(s) + "'");
            }
            return checked(*t, "VX_FORCE_TARGET");
        }

    } // namespace

    std::string_view name(const Target t) noexcept {
        switch (t) {
        case Target::scalar:
            return "scalar";
        case Target::v3:
            return "v3";
        case Target::v4:
            return "v4";
        }
        return "?";
    }

    std::optional<Target> parse(const std::string_view s) noexcept {
        if (s == "scalar") {
            return Target::scalar;
        }
        if (s == "v3" || s == "avx2") {
            return Target::v3;
        }
        if (s == "v4" || s == "avx512") {
            return Target::v4;
        }
        return std::nullopt;
    }

    bool available(const Target t) noexcept {
        switch (t) {
        case Target::scalar:
            return true;
        case Target::v3:
            return cpu().v3;
        case Target::v4:
            return cpu().v4;
        }
        return false;
    }

    Target best() noexcept { return cpu().v4 ? Target::v4 : cpu().v3 ? Target::v3 : Target::scalar; }

    std::span<const Target> supported() noexcept {
        const Supported& s = supported_list();
        return {s.list.data(), s.count};
    }

    namespace detail {

        std::atomic<std::uint8_t> g_active{k_unresolved};

        std::uint8_t resolve() {
            const auto t = static_cast<std::uint8_t>(from_environment());
            std::uint8_t expected = k_unresolved;
            g_active.compare_exchange_strong(expected, t, std::memory_order_relaxed);
            return g_active.load(std::memory_order_relaxed);
        }

    } // namespace detail

    Target active() { return static_cast<Target>(detail::slot()); }

    void force(const Target t) {
        detail::g_active.store(static_cast<std::uint8_t>(checked(t, "vx::target::force")), std::memory_order_relaxed);
    }

    void reset() { detail::g_active.store(detail::k_unresolved, std::memory_order_relaxed); }

    Scoped::Scoped(const Target t) : previous_(detail::g_active.load(std::memory_order_relaxed)) { force(t); }

    Scoped::~Scoped() { detail::g_active.store(previous_, std::memory_order_relaxed); }

} // namespace vx::target

namespace vx::target::detail {

    void throw_kernel_not_built() {
        throw Error("target.not_built", "this kernel has no body for the active target '" +
                                            std::string(name(active())) +
                                            "' or any narrower one; add the target to its vx_multiversion list");
    }

} // namespace vx::target::detail
