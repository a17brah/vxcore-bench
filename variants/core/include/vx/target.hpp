#pragma once

/// Targets and their selection at run time.
///
/// `best()` is the widest target this CPU and operating system can execute. `active()` is the target kernels run on:
/// `best()` unless `VX_FORCE_TARGET` (`scalar`, `v3`, `v4`, `auto`; read once) or `force()` narrowed it. An override
/// can only narrow: asking for a target the host cannot execute throws `vx::Error` (`target.unavailable`), it never
/// leads to an illegal instruction.
///
/// Results do not depend on the target (the width-invariance guarantee), so the choice only changes speed.

#include "vx/base/config.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace vx {

    enum class Target : std::uint8_t {
        scalar = VX_TARGET_ID_SCALAR,
        v3 = VX_TARGET_ID_V3,
        v4 = VX_TARGET_ID_V4,
    };

    inline constexpr std::size_t k_target_count = 3;

    namespace target {

        /// The target this translation unit was compiled for.
        inline constexpr Target compiled = static_cast<Target>(VX_TARGET_ID);

        [[nodiscard]] std::string_view name(Target t) noexcept;
        [[nodiscard]] std::optional<Target> parse(std::string_view name) noexcept;

        /// True when the CPU has the target's instructions and the operating system saves its registers.
        [[nodiscard]] bool available(Target t) noexcept;

        /// The widest available target.
        [[nodiscard]] Target best() noexcept;

        /// The available targets, narrowest first. `scalar` is always there.
        [[nodiscard]] std::span<const Target> supported() noexcept;

        /// The target kernels run on. Throws `vx::Error` on the first call if `VX_FORCE_TARGET` names an unknown or
        /// unavailable target.
        [[nodiscard]] Target active();

        /// Makes `t` the active target for the whole process. Throws `vx::Error` if it is not available.
        void force(Target t);

        /// Returns to `VX_FORCE_TARGET` or `best()`.
        void reset();

        /// `force(t)` for the lifetime of the object. For tests; it changes process-wide state, so two threads must
        /// not hold one at the same time.
        class Scoped {
          public:
            explicit Scoped(Target t);
            ~Scoped();
            Scoped(const Scoped&) = delete;
            Scoped& operator=(const Scoped&) = delete;

          private:
            std::uint8_t previous_;
        };

        namespace detail {
            inline constexpr std::uint8_t k_unresolved = 0xFF;
            extern std::atomic<std::uint8_t> g_active;
            [[nodiscard]] std::uint8_t resolve();

            /// The active target as an index, one load on the hot path.
            [[nodiscard]] inline std::uint8_t slot() {
                const std::uint8_t s = g_active.load(std::memory_order_relaxed);
                return s != k_unresolved ? s : resolve();
            }
        } // namespace detail

    } // namespace target

} // namespace vx
