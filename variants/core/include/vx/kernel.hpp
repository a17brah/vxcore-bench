#pragma once

/// Kernels: functions written once, compiled once per target, selected at run time.
///
///     // payoff_kernels.cpp, listed in the build with: vx_multiversion(my_lib SOURCES payoff_kernels.cpp)
///     #include <vx/kernel.hpp>
///     #include <vx/simd.hpp>
///
///     VX_KERNEL(double, sum_of_squares, (const double* x, std::size_t n)) {
///         vx::Batch<double> acc;                       // 1, 4 or 8 lanes: the code does not say
///         ...
///     }
///
///     // payoff_kernels.hpp
///     VX_KERNEL_DECLARE(double, sum_of_squares, (const double* x, std::size_t n));
///
///     // anywhere
///     double s = sum_of_squares(data, n);              // runs the best target this CPU has
///
/// `sum_of_squares` is a `vx::Kernel` object: calling it reads the active target (one load) and jumps to that target's
/// compiled body. `vx_multiversion` compiles the file once per target, each time with that target's flags, and keeps
/// every symbol of those objects private except the kernel bodies, so no caller can pick up a wide instruction by
/// accident.
///
/// A file with `VX_KERNEL` that is compiled as an ordinary source (no `vx_multiversion`) still works: the kernel then
/// has one body, for the target of that file's own flags.
///
/// Rules for a kernel file:
///   - parameters and results are plain data (pointers, spans, numbers, plain structs). A `Batch` cannot cross a
///     kernel boundary: its type is different in every target, so that mistake does not link.
///   - no object with a constructor at namespace scope: it would run wide code at start-up on every CPU. The build
///     checks this.
///   - a return type or parameter list with a comma outside parentheses needs an alias, as in any macro.

#include "vx/base/config.hpp"
#include "vx/target.hpp"

#include <cstddef>
#include <optional>
#include <utility>

namespace vx {

    namespace target::detail {
        /// Throws `vx::Error` (`target.not_built`).
        [[noreturn]] void throw_kernel_not_built();
    } // namespace target::detail

    template<class Signature>
    class Kernel;

    template<class R, class... A>
    class Kernel<R(A...)> {
      public:
        using pointer = R (*)(A...);

        /// One body per target. Bit `t` of `built` says whether the body of target `t` exists (its pointer is ignored
        /// otherwise). The active target runs its own body, or the widest narrower one that was built. If nothing at
        /// or below it was built, the call throws `vx::Error` (`target.not_built`): a wider body is never run in its
        /// place.
        constexpr Kernel(unsigned built, pointer scalar, pointer v3, pointer v4) noexcept {
            const pointer body[k_target_count] = {scalar, v3, v4};
            for (std::size_t t = 0; t < k_target_count; ++t) {
                fn_[t] = &Kernel::not_built;
                runs_[t] = k_none;
                for (std::size_t c = t + 1; c-- > 0;) {
                    if ((built >> c) & 1u) {
                        fn_[t] = body[c];
                        runs_[t] = static_cast<std::uint8_t>(c);
                        break;
                    }
                }
            }
        }

        /// A single body, compiled for `target`.
        constexpr Kernel(Target target, pointer body) noexcept
            : Kernel(1u << static_cast<unsigned>(target), body, body, body) {}

        R operator()(A... args) const { return fn_[target::detail::slot()](std::forward<A>(args)...); }

        /// The body the active target runs, to hoist the selection out of a loop.
        [[nodiscard]] pointer resolve() const { return fn_[target::detail::slot()]; }

        /// The target whose body runs when `active` is the active target, or nothing if the call would throw.
        [[nodiscard]] constexpr std::optional<Target> runs(Target active) const noexcept {
            const std::uint8_t r = runs_[static_cast<std::size_t>(active)];
            return r == k_none ? std::nullopt : std::optional<Target>(static_cast<Target>(r));
        }

        /// True if a body was compiled for exactly this target.
        [[nodiscard]] constexpr bool built(Target t) const noexcept {
            return runs_[static_cast<std::size_t>(t)] == static_cast<std::uint8_t>(t);
        }

      private:
        static constexpr std::uint8_t k_none = 0xFF;
        static R not_built(A...) { target::detail::throw_kernel_not_built(); }

        pointer fn_[k_target_count];
        std::uint8_t runs_[k_target_count];
    };

} // namespace vx

/// For a header: `VX_KERNEL_DECLARE(double, sum_of_squares, (const double* x, std::size_t n));`
#define VX_KERNEL_DECLARE(ret, name, params) extern const ::vx::Kernel<ret params> name

#if defined(VX_KERNEL_MODE_TARGET)

// One of the per-target compilations of a `vx_multiversion` source: define this target's body, nothing else.
#if !defined(VX_KERNEL_EXPECT_TARGET) || VX_KERNEL_EXPECT_TARGET != VX_TARGET_ID
#error                                                                                                                 \
    "vx_multiversion: the flags of this compilation do not select the target it was started for (a -march or -m flag of the project overrides the target's)"
#endif
#if (VX_TARGET_ID == VX_TARGET_ID_SCALAR && defined(__AVX__)) ||                                                       \
    (VX_TARGET_ID == VX_TARGET_ID_V3 && defined(__AVX512F__))
#error "vx_multiversion: a project flag enables instructions wider than this target"
#endif

#define VX_KERNEL(ret, name, params)                                                                                   \
    namespace vx_kernel_entry {                                                                                        \
        namespace VX_TARGET_NS {                                                                                       \
            ret name params;                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
    ret vx_kernel_entry::VX_TARGET_NS::name params

#elif defined(VX_KERNEL_MODE_DISPATCH)

// The dispatch compilation of a `vx_multiversion` source: define the `Kernel` object over the per-target bodies. The
// body that follows the macro becomes a template that is never instantiated.
#if VX_KERNEL_HAVE_SCALAR
#define VX_KERNEL_DECL_SCALAR_(ret, name, params)                                                                      \
    namespace scalar {                                                                                                 \
        ret name params;                                                                                               \
    }
#define VX_KERNEL_PTR_SCALAR_(name) &vx_kernel_entry::scalar::name
#else
#define VX_KERNEL_DECL_SCALAR_(ret, name, params)
#define VX_KERNEL_PTR_SCALAR_(name) nullptr
#endif
#if VX_KERNEL_HAVE_V3
#define VX_KERNEL_DECL_V3_(ret, name, params)                                                                          \
    namespace v3 {                                                                                                     \
        ret name params;                                                                                               \
    }
#define VX_KERNEL_PTR_V3_(name) &vx_kernel_entry::v3::name
#else
#define VX_KERNEL_DECL_V3_(ret, name, params)
#define VX_KERNEL_PTR_V3_(name) nullptr
#endif
#if VX_KERNEL_HAVE_V4
#define VX_KERNEL_DECL_V4_(ret, name, params)                                                                          \
    namespace v4 {                                                                                                     \
        ret name params;                                                                                               \
    }
#define VX_KERNEL_PTR_V4_(name) &vx_kernel_entry::v4::name
#else
#define VX_KERNEL_DECL_V4_(ret, name, params)
#define VX_KERNEL_PTR_V4_(name) nullptr
#endif

#define VX_KERNEL(ret, name, params)                                                                                   \
    namespace vx_kernel_entry {                                                                                        \
        VX_KERNEL_DECL_SCALAR_(ret, name, params)                                                                      \
        VX_KERNEL_DECL_V3_(ret, name, params)                                                                          \
        VX_KERNEL_DECL_V4_(ret, name, params)                                                                          \
    }                                                                                                                  \
    extern constinit const ::vx::Kernel<ret params> name;                                                              \
    constinit const ::vx::Kernel<ret params> name{                                                                     \
        VX_KERNEL_HAVE_SCALAR | (VX_KERNEL_HAVE_V3 << 1) | (VX_KERNEL_HAVE_V4 << 2), VX_KERNEL_PTR_SCALAR_(name),      \
        VX_KERNEL_PTR_V3_(name), VX_KERNEL_PTR_V4_(name)};                                                             \
    template<int>                                                                                                      \
    [[maybe_unused]] static ret VX_CAT(name, _vx_body_not_compiled_here_) params

#else

// An ordinary compilation: one body, for the target of this file's flags.
#define VX_KERNEL(ret, name, params)                                                                                   \
    namespace vx_kernel_entry {                                                                                        \
        namespace VX_TARGET_NS {                                                                                       \
            ret name params;                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
    extern constinit const ::vx::Kernel<ret params> name;                                                              \
    constinit const ::vx::Kernel<ret params> name{::vx::target::compiled, &vx_kernel_entry::VX_TARGET_NS::name};       \
    ret vx_kernel_entry::VX_TARGET_NS::name params

#endif
